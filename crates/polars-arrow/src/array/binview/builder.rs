use std::marker::PhantomData;
use std::sync::LazyLock;

use hashbrown::hash_map::Entry;
use polars_buffer::Buffer;
use polars_utils::IdxSize;
use polars_utils::aliases::{InitHashMaps, PlHashMap};

use crate::array::binview::{
    BINVIEW_ARROW_BUFFER_LEN_LIMIT, DEFAULT_BLOCK_SIZE, MAX_EXP_BLOCK_SIZE,
};
use crate::array::builder::{ShareStrategy, StaticArrayBuilder};
use crate::array::{Array, BINVIEW_MAX_ROW_BYTE_LEN, BinaryViewArrayGeneric, View, ViewType};
use crate::bitmap::utils::ZipValidity;
use crate::bitmap::{Bitmap, OptBitmapBuilder};
use crate::datatypes::ArrowDataType;
use crate::pushable::Pushable;

static PLACEHOLDER_BUFFER: LazyLock<Buffer<u8>> = LazyLock::new(|| Buffer::from_static(&[]));

pub struct BinaryViewArrayGenericBuilder<V: ViewType + ?Sized> {
    dtype: ArrowDataType,
    views: Vec<View>,
    active_buffer: Vec<u8>,
    active_buffer_idx: u32,
    buffer_set: Vec<Buffer<u8>>,
    stolen_buffers: PlHashMap<usize, u32>,

    // With these we can amortize buffer set translation costs if repeatedly
    // stealing from the same set of buffers.
    last_buffer_set_stolen_from: Option<Buffer<Buffer<u8>>>,
    buffer_set_translation_idxs: Vec<(u32, u32)>, // (idx, generation)
    buffer_set_translation_generation: u32,

    validity: OptBitmapBuilder,
    /// Total bytes length if we would concatenate them all.
    total_bytes_len: usize,
    /// Total bytes in the buffer set (excluding remaining capacity).
    total_buffer_len: usize,
    view_type: PhantomData<V>,
}

impl<V: ViewType + ?Sized> BinaryViewArrayGenericBuilder<V> {
    pub fn new(dtype: ArrowDataType) -> Self {
        Self {
            dtype,
            views: Vec::new(),
            active_buffer: Vec::new(),
            active_buffer_idx: 0,
            buffer_set: Vec::new(),
            stolen_buffers: PlHashMap::new(),
            last_buffer_set_stolen_from: None,
            buffer_set_translation_idxs: Vec::new(),
            buffer_set_translation_generation: 0,
            validity: OptBitmapBuilder::default(),
            total_bytes_len: 0,
            total_buffer_len: 0,
            view_type: PhantomData,
        }
    }

    #[inline]
    fn reserve_active_buffer(&mut self, additional: usize) {
        let len = self.active_buffer.len();
        let cap = self.active_buffer.capacity();
        if len.saturating_add(additional) > usize::min(BINVIEW_ARROW_BUFFER_LEN_LIMIT, cap) {
            self.reserve_active_buffer_slow(additional);
        }
    }

    #[cold]
    fn reserve_active_buffer_slow(&mut self, additional: usize) {
        assert!(
            additional <= BINVIEW_MAX_ROW_BYTE_LEN,
            "strings longer than 2^32 - 2 are not supported"
        );

        const {
            assert!(MAX_EXP_BLOCK_SIZE < BINVIEW_ARROW_BUFFER_LEN_LIMIT);
        }

        // Allocate a new buffer and flush the old buffer.
        let new_capacity = usize::max(
            additional,
            (self.active_buffer.capacity() * 2).clamp(DEFAULT_BLOCK_SIZE, MAX_EXP_BLOCK_SIZE),
        );

        let old_buffer =
            core::mem::replace(&mut self.active_buffer, Vec::with_capacity(new_capacity));
        if !old_buffer.is_empty() {
            //  Replace dummy with real buffer.
            self.buffer_set[self.active_buffer_idx as usize] = Buffer::from(old_buffer);
        }
        self.active_buffer_idx = self.buffer_set.len().try_into().unwrap();
        self.buffer_set.push(PLACEHOLDER_BUFFER.clone()) // Push placeholder so active_buffer_idx stays valid.
    }

    pub fn push_value_ignore_validity(&mut self, bytes: &V) {
        let bytes = bytes.to_bytes();
        self.total_bytes_len += bytes.len();
        unsafe {
            let view = if bytes.len() > View::MAX_INLINE_SIZE as usize {
                self.reserve_active_buffer(bytes.len());

                let offset = self.active_buffer.len() as u32; // Ensured no overflow by reserve_active_buffer.
                self.active_buffer.extend_from_slice(bytes);
                self.total_buffer_len += bytes.len();
                View::new_noninline_unchecked(bytes, self.active_buffer_idx, offset)
            } else {
                View::new_inline_unchecked(bytes)
            };
            self.views.push(view);
        }
    }

    /// # Safety
    /// The view must be inline.
    pub unsafe fn push_inline_view_ignore_validity(&mut self, view: View) {
        debug_assert!(view.is_inline());
        self.total_bytes_len += view.length as usize;
        self.views.push(view);
    }

    pub fn push_null_ignore_validity(&mut self) {
        self.views.push(View::default());
    }

    /// Freeze with a validity that was built separately. Validity pushed to this builder is
    /// dropped.
    pub fn freeze_with_validity(mut self, validity: Option<Bitmap>) -> BinaryViewArrayGeneric<V> {
        // Flush active buffer and/or remove extra placeholder buffer.
        if !self.active_buffer.is_empty() {
            self.buffer_set[self.active_buffer_idx as usize] = Buffer::from(self.active_buffer);
        } else if self.buffer_set.last().is_some_and(|b| b.is_empty()) {
            self.buffer_set.pop();
        }

        unsafe {
            BinaryViewArrayGeneric::new_unchecked(
                self.dtype,
                Buffer::from(self.views),
                Buffer::from(self.buffer_set),
                validity,
                Some(self.total_bytes_len),
                self.total_buffer_len,
            )
        }
    }

    fn switch_active_stealing_bufferset_to(&mut self, buffer_set: &Buffer<Buffer<u8>>) {
        if self
            .last_buffer_set_stolen_from
            .as_ref()
            .is_some_and(|stolen_bs| {
                stolen_bs.as_ptr() == buffer_set.as_ptr() && stolen_bs.len() >= buffer_set.len()
            })
        {
            return; // Already active.
        }

        // Switch to new generation (invalidating all old translation indices),
        // and resizing the buffer with invalid indices if necessary.
        let old_gen = self.buffer_set_translation_generation;
        self.buffer_set_translation_generation = old_gen.wrapping_add(1);
        if self.buffer_set_translation_idxs.len() < buffer_set.len() {
            self.buffer_set_translation_idxs
                .resize(buffer_set.len(), (0, old_gen));
        }
        self.last_buffer_set_stolen_from = Some(buffer_set.clone());
    }

    #[inline(always)]
    unsafe fn translate_view(
        &mut self,
        mut view: View,
        other_bufferset: &Buffer<Buffer<u8>>,
    ) -> View {
        // Translate from old array-local buffer idx to global stolen buffer idx.
        let (new_buffer_idx, gen_) = *self
            .buffer_set_translation_idxs
            .get_unchecked(view.buffer_idx as usize);
        view.buffer_idx = if gen_ == self.buffer_set_translation_generation {
            new_buffer_idx
        } else {
            self.steal_buffer(view.buffer_idx, other_bufferset)
        };
        view
    }

    #[inline(never)]
    unsafe fn steal_buffer(
        &mut self,
        buffer_idx: u32,
        other_bufferset: &Buffer<Buffer<u8>>,
    ) -> u32 {
        // This buffer index wasn't seen before for this array, do a dedup lookup.
        // Since we map by starting pointer and different subslices may have different lengths, we expand
        // the buffer to the maximum it could be.
        let buffer = other_bufferset
            .get_unchecked(buffer_idx as usize)
            .clone()
            .expand_end_to_storage();
        let buf_id = buffer.as_slice().as_ptr().addr();
        let idx = match self.stolen_buffers.entry(buf_id) {
            Entry::Occupied(o) => *o.get(),
            Entry::Vacant(v) => {
                let idx = self.buffer_set.len() as u32;
                self.total_buffer_len += buffer.len();
                self.buffer_set.push(buffer);
                v.insert(idx);
                idx
            },
        };

        // Cache result for future lookups.
        *self
            .buffer_set_translation_idxs
            .get_unchecked_mut(buffer_idx as usize) = (idx, self.buffer_set_translation_generation);
        idx
    }

    /// Resolves [`ShareStrategy::IfNotLarger`] for appending `valid_views` of `other` `repeats`
    /// times, where the views of nulls are left out because a copy has no bytes for them.
    fn share_if_not_larger(
        other: &BinaryViewArrayGeneric<V>,
        valid_views: impl Iterator<Item = View>,
        repeats: usize,
    ) -> ShareStrategy {
        let copied_bytes = valid_views
            .filter(|view| view.length > View::MAX_INLINE_SIZE)
            .map(|view| view.length as usize)
            .sum::<usize>();
        if repeats * copied_bytes >= other.total_buffer_len() {
            ShareStrategy::Always
        } else {
            ShareStrategy::Never
        }
    }

    fn share_subslice_if_not_larger(
        other: &BinaryViewArrayGeneric<V>,
        start: usize,
        length: usize,
        repeats: usize,
    ) -> ShareStrategy {
        let views = other.views()[start..start + length].iter().copied();
        let validity = other.validity();
        let validity = validity.map(|validity| validity.clone().sliced(start, length));
        let valid_views = ZipValidity::new_with_validity(views, validity.as_ref()).flatten();
        Self::share_if_not_larger(other, valid_views, repeats)
    }

    /// # Safety
    /// The indices must be in bounds.
    unsafe fn share_gather_if_not_larger(
        other: &BinaryViewArrayGeneric<V>,
        idxs: impl Iterator<Item = usize>,
    ) -> ShareStrategy {
        let views = other.views().as_slice();
        unsafe {
            if let Some(validity) = other.validity() {
                let valid_idxs = idxs.filter(|idx| validity.get_bit_unchecked(*idx));
                let valid_views = valid_idxs.map(|idx| *views.get_unchecked(idx));
                Self::share_if_not_larger(other, valid_views, 1)
            } else {
                let valid_views = idxs.map(|idx| *views.get_unchecked(idx));
                Self::share_if_not_larger(other, valid_views, 1)
            }
        }
    }

    /// The views are first copied as they are, so that a gather can have many loads in flight,
    /// and then translated to buffers of this builder.
    unsafe fn extend_views_dedup_ignore_validity(
        &mut self,
        views: impl IntoIterator<Item = View>,
        other_bufferset: &Buffer<Buffer<u8>>,
    ) {
        self.switch_active_stealing_bufferset_to(other_bufferset);

        let start = self.views.len();
        self.views.extend(views);
        let mut total_bytes_len = 0;
        for i in start..self.views.len() {
            let view = *self.views.get_unchecked(i);
            total_bytes_len += view.length as usize;
            if view.length > View::MAX_INLINE_SIZE {
                *self.views.get_unchecked_mut(i) = self.translate_view(view, other_bufferset);
            }
        }
        self.total_bytes_len += total_bytes_len;
    }

    unsafe fn extend_views_each_repeated_dedup_ignore_validity(
        &mut self,
        views: impl IntoIterator<Item = View>,
        repeats: usize,
        other_bufferset: &Buffer<Buffer<u8>>,
    ) {
        // TODO: if there are way more buffers than length translate per-view
        // rather than all at once.
        self.switch_active_stealing_bufferset_to(other_bufferset);

        for mut view in views {
            if view.length > View::MAX_INLINE_SIZE {
                view = self.translate_view(view, other_bufferset);
            }
            self.total_bytes_len += repeats * view.length as usize;
            for _ in 0..repeats {
                self.views.push(view);
            }
        }
    }
}

impl<V: ViewType + ?Sized> StaticArrayBuilder for BinaryViewArrayGenericBuilder<V> {
    type Array = BinaryViewArrayGeneric<V>;

    fn dtype(&self) -> &ArrowDataType {
        &self.dtype
    }

    fn reserve(&mut self, additional: usize) {
        self.views.reserve(additional);
        self.validity.reserve(additional);
    }

    fn freeze(mut self) -> Self::Array {
        let validity = core::mem::take(&mut self.validity).into_opt_validity();
        self.freeze_with_validity(validity)
    }

    fn freeze_reset(&mut self) -> Self::Array {
        // Flush active buffer and/or remove extra placeholder buffer.
        if !self.active_buffer.is_empty() {
            self.buffer_set[self.active_buffer_idx as usize] =
                Buffer::from(core::mem::take(&mut self.active_buffer));
        } else if self.buffer_set.last().is_some_and(|b| b.is_empty()) {
            self.buffer_set.pop();
        }

        let out = unsafe {
            BinaryViewArrayGeneric::new_unchecked(
                self.dtype.clone(),
                Buffer::from(core::mem::take(&mut self.views)),
                Buffer::from(core::mem::take(&mut self.buffer_set)),
                core::mem::take(&mut self.validity).into_opt_validity(),
                Some(self.total_bytes_len),
                self.total_buffer_len,
            )
        };

        self.total_buffer_len = 0;
        self.total_bytes_len = 0;
        self.active_buffer_idx = 0;
        self.stolen_buffers.clear();
        self.last_buffer_set_stolen_from = None;
        out
    }

    fn len(&self) -> usize {
        self.views.len()
    }

    fn extend_nulls(&mut self, length: usize) {
        self.views.extend_constant(length, View::default());
        self.validity.extend_constant(length, false);
    }

    fn subslice_extend(
        &mut self,
        other: &Self::Array,
        start: usize,
        length: usize,
        share: ShareStrategy,
    ) {
        self.views.reserve(length);

        unsafe {
            match share {
                ShareStrategy::Never => {
                    if let Some(v) = other.validity() {
                        for i in start..start + length {
                            if v.get_bit_unchecked(i) {
                                self.push_value_ignore_validity(other.value_unchecked(i));
                            } else {
                                self.views.push(View::default())
                            }
                        }
                    } else {
                        for i in start..start + length {
                            self.push_value_ignore_validity(other.value_unchecked(i));
                        }
                    }
                },
                ShareStrategy::Always => {
                    let other_views = &other.views()[start..start + length];
                    self.extend_views_dedup_ignore_validity(
                        other_views.iter().copied(),
                        other.data_buffers(),
                    );
                },
                ShareStrategy::IfNotLarger => {
                    let share = Self::share_subslice_if_not_larger(other, start, length, 1);
                    return self.subslice_extend(other, start, length, share);
                },
            }
        }

        self.validity
            .subslice_extend_from_opt_validity(other.validity(), start, length);
    }

    fn subslice_extend_each_repeated(
        &mut self,
        other: &Self::Array,
        start: usize,
        length: usize,
        repeats: usize,
        share: ShareStrategy,
    ) {
        self.views.reserve(length * repeats);

        unsafe {
            match share {
                ShareStrategy::Never => {
                    if let Some(v) = other.validity() {
                        for i in start..start + length {
                            if v.get_bit_unchecked(i) {
                                for _ in 0..repeats {
                                    self.push_value_ignore_validity(other.value_unchecked(i));
                                }
                            } else {
                                for _ in 0..repeats {
                                    self.views.push(View::default())
                                }
                            }
                        }
                    } else {
                        for i in start..start + length {
                            for _ in 0..repeats {
                                self.push_value_ignore_validity(other.value_unchecked(i));
                            }
                        }
                    }
                },
                ShareStrategy::Always => {
                    let other_views = &other.views()[start..start + length];
                    self.extend_views_each_repeated_dedup_ignore_validity(
                        other_views.iter().copied(),
                        repeats,
                        other.data_buffers(),
                    );
                },
                ShareStrategy::IfNotLarger => {
                    let share = Self::share_subslice_if_not_larger(other, start, length, repeats);
                    return self
                        .subslice_extend_each_repeated(other, start, length, repeats, share);
                },
            }
        }

        self.validity
            .subslice_extend_each_repeated_from_opt_validity(
                other.validity(),
                start,
                length,
                repeats,
            );
    }

    unsafe fn gather_extend(
        &mut self,
        other: &Self::Array,
        idxs: &[IdxSize],
        share: ShareStrategy,
    ) {
        self.views.reserve(idxs.len());

        unsafe {
            match share {
                ShareStrategy::Never => {
                    if let Some(v) = other.validity() {
                        for idx in idxs {
                            if v.get_bit_unchecked(*idx as usize) {
                                self.push_value_ignore_validity(
                                    other.value_unchecked(*idx as usize),
                                );
                            } else {
                                self.views.push(View::default())
                            }
                        }
                    } else {
                        for idx in idxs {
                            self.push_value_ignore_validity(other.value_unchecked(*idx as usize));
                        }
                    }
                },
                ShareStrategy::Always => {
                    let other_view_slice = other.views().as_slice();
                    let other_views = idxs
                        .iter()
                        .map(|idx| *other_view_slice.get_unchecked(*idx as usize));
                    self.extend_views_dedup_ignore_validity(other_views, other.data_buffers());
                },
                ShareStrategy::IfNotLarger => {
                    let idxs_iter = idxs.iter().map(|idx| *idx as usize);
                    let share = Self::share_gather_if_not_larger(other, idxs_iter);
                    return self.gather_extend(other, idxs, share);
                },
            }
        }

        self.validity
            .gather_extend_from_opt_validity(other.validity(), idxs);
    }

    fn opt_gather_extend(&mut self, other: &Self::Array, idxs: &[IdxSize], share: ShareStrategy) {
        self.views.reserve(idxs.len());

        unsafe {
            match share {
                ShareStrategy::Never => {
                    if let Some(v) = other.validity() {
                        for idx in idxs {
                            if (*idx as usize) < v.len() && v.get_bit_unchecked(*idx as usize) {
                                self.push_value_ignore_validity(
                                    other.value_unchecked(*idx as usize),
                                );
                            } else {
                                self.views.push(View::default())
                            }
                        }
                    } else {
                        for idx in idxs {
                            if (*idx as usize) < other.len() {
                                self.push_value_ignore_validity(
                                    other.value_unchecked(*idx as usize),
                                );
                            } else {
                                self.views.push(View::default())
                            }
                        }
                    }
                },
                ShareStrategy::Always => {
                    let other_view_slice = other.views().as_slice();
                    let other_views = idxs.iter().map(|idx| {
                        other_view_slice
                            .get(*idx as usize)
                            .copied()
                            .unwrap_or_default()
                    });
                    self.extend_views_dedup_ignore_validity(other_views, other.data_buffers());
                },
                ShareStrategy::IfNotLarger => {
                    // An index that is out of bounds is a null.
                    let in_bounds = idxs
                        .iter()
                        .filter_map(|idx| ((*idx as usize) < other.len()).then_some(*idx as usize));
                    let share = Self::share_gather_if_not_larger(other, in_bounds);
                    return self.opt_gather_extend(other, idxs, share);
                },
            }
        }

        self.validity
            .opt_gather_extend_from_opt_validity(other.validity(), idxs, other.len());
    }
}
