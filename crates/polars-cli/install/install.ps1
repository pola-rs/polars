# Installs the `polars` CLI on Windows.
#
#   irm https://install.polars.io/cli/install.ps1 | iex
#   irm https://install.polars.io/cli/0.10.0/install.ps1 | iex
#
# Environment:
#   POLARS_CLI_VERSION       version to install; default: the version this script was released with
#   POLARS_CLI_INSTALL_DIR   folder for `polars.exe`; default: %LOCALAPPDATA%\Programs\polars
#   POLARS_CLI_DOWNLOAD_URL  release folder to download from: an https URL or a local folder
#   POLARS_CLI_MODIFY_PATH   1: add the folder to the user's PATH
#   POLARS_CLI_FORCE         1: replace a `polars.exe` this installer did not install
#   POLARS_CLI_QUIET         1: print errors only
#
# Run as a file, it exits with 0 installed; 1 failed; 2 usage error; 3 this machine is not
# supported. Through `iex`, a failure is an error: `powershell -c "irm ... | iex"` exits with 1, and
# an open session stays open.

& {
  Set-StrictMode -Version 3.0
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'

  # Set by the release workflow.
  $ReleaseVersion = '@POLARS_CLI_VERSION@'
  $RepoUrl = 'https://github.com/pola-rs/polars-cli'

  $quiet = $env:POLARS_CLI_QUIET -eq '1'

  function Say([string] $Message) {
    if (-not $quiet) { Write-Host $Message }
  }

  function Fail([string] $Message, [int] $Code = 1) {
    $err = [System.Exception]::new("polars install: $Message")
    $err.Data['ExitCode'] = $Code
    throw $err
  }

  function Install-PolarsCli {
    $version = $env:POLARS_CLI_VERSION
    if (-not $version) {
      if ($ReleaseVersion.StartsWith('@')) {
        Fail 'set POLARS_CLI_VERSION: this copy of the installer is not from a release' 2
      }
      $version = $ReleaseVersion
    }
    if ($version -notmatch '^\d+\.\d+\.\d+$') {
      Fail "POLARS_CLI_VERSION must be a version such as 0.10.0, not '$version'" 2
    }

    # The machine's architecture, also from an x64 PowerShell on Arm.
    $native = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment').PROCESSOR_ARCHITECTURE
    switch ($native) {
      'AMD64' { $arch = 'x86_64' }
      'ARM64' { $arch = 'aarch64' }
      default { Fail "no polars build for $native processors" 3 }
    }
    $target = "$arch-pc-windows-msvc"

    # The x86-64 build needs AVX2, FMA and BMI2. PowerShell 7 checks all three; Windows PowerShell asks
    # Windows for AVX2 (feature 40, known from Windows 10 2004). Running the binary checks the rest.
    if ($arch -eq 'x86_64') {
      $missing = $null
      try {
        if ($PSVersionTable.PSVersion.Major -ge 7) {
          $missing = @(
            @('AVX2', [System.Runtime.Intrinsics.X86.Avx2]::IsSupported),
            @('FMA', [System.Runtime.Intrinsics.X86.Fma]::IsSupported),
            @('BMI2', [System.Runtime.Intrinsics.X86.Bmi2]::IsSupported)
          ) | Where-Object { -not $_[1] } | ForEach-Object { $_[0] } | Select-Object -First 1
        } elseif ([Environment]::OSVersion.Version.Build -ge 19041) {
          Add-Type -Namespace PolarsInstall -Name Cpu -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);'
          if (-not [PolarsInstall.Cpu]::IsProcessorFeaturePresent(40)) { $missing = 'AVX2' }
        }
      } catch { }
      if ($missing) {
        Fail "this CPU lacks $missing, which polars needs on x86-64 (Intel since 2013, AMD since 2015). In a virtual machine, give it the host's CPU type." 3
      }
    }

    # Where to install, and whether the `polars.exe` there is ours to replace.
    $installDir = $env:POLARS_CLI_INSTALL_DIR
    if (-not $installDir) { $installDir = Join-Path $env:LOCALAPPDATA 'Programs\polars' }
    # Not GetFullPath: it resolves from the process's folder, which `cd` does not change.
    $installDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($installDir).TrimEnd('\')
    if ($installDir.Contains(';')) { Fail "POLARS_CLI_INSTALL_DIR cannot be on PATH: it holds a ';'" 2 }
    $dest = Join-Path $installDir 'polars.exe'
    # The receipt holds the sha256 of each `polars.exe` this installer wrote, in UTF-8 for both
    # PowerShell versions.
    $receiptDir = Join-Path $env:LOCALAPPDATA 'polars-cli'
    $receipt = Join-Path $receiptDir 'install-receipt'
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    function Read-Receipt {
      if (Test-Path -LiteralPath $receipt) { [System.IO.File]::ReadAllLines($receipt, $utf8) } else { @() }
    }
    # Adds the line $Added. Of older lines for $dest, keeps $Old. Replaced in one step, so an
    # interruption never loses the receipt.
    function Write-Receipt([string] $Added, [string] $Old) {
      $newReceipt = "$receipt.$([guid]::NewGuid().ToString('N')).new"
      try {
        New-Item -ItemType Directory -Force -Path $receiptDir | Out-Null
        $lines = @(Read-Receipt | Where-Object { $_ -ne $Added -and ($_ -eq $Old -or $_.Substring($_.IndexOf(' ') + 1) -ne $dest) }) + $Added
        [System.IO.File]::WriteAllLines($newReceipt, [string[]] $lines, $utf8)
        if (Test-Path -LiteralPath $receipt) {
          # Not $null, which PowerShell passes as '': that fails.
          [System.IO.File]::Replace($newReceipt, $receipt, [NullString]::Value)
        } else {
          Move-Item -LiteralPath $newReceipt -Destination $receipt
        }
        $true
      } catch {
        $false
      } finally {
        Remove-Item -LiteralPath $newReceipt -Force -ErrorAction SilentlyContinue
      }
    }
    function Get-Sha256([string] $Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLower() }
    function Assert-Ours {
      # A folder is never replaced, also not by force.
      if (Test-Path -LiteralPath $dest -PathType Container) { Fail "$dest is a folder; set POLARS_CLI_INSTALL_DIR to install elsewhere" }
      if ((Test-Path -LiteralPath $dest) -and $env:POLARS_CLI_FORCE -ne '1') {
        $link = (Get-Item -LiteralPath $dest -Force).Attributes -band [IO.FileAttributes]::ReparsePoint
        $ours = -not $link -and (@(Read-Receipt) -contains "$(Get-Sha256 $dest) $dest")
        if (-not $ours) {
          Fail "$dest was not installed by this installer: remove it, set POLARS_CLI_INSTALL_DIR to install elsewhere, or set POLARS_CLI_FORCE=1 to replace it"
        }
      }
    }
    Assert-Ours

    # Downloads.
    $source = $env:POLARS_CLI_DOWNLOAD_URL
    if (-not $source) { $source = "$RepoUrl/releases/download/$version" }
    if ($source -like 'http://*') { Fail 'POLARS_CLI_DOWNLOAD_URL must use https, or name a local folder' 2 }
    $source = $source.TrimEnd('/', '\')
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("polars-install-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
      function Fetch([string] $Name) {
        $out = Join-Path $tmp $Name
        try {
          if ($source -like 'https://*') {
            # 0 leaves the choice to Windows.
            if ([int] [Net.ServicePointManager]::SecurityProtocol -ne 0) {
              [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            }
            Invoke-WebRequest -UseBasicParsing -Uri "$source/$Name" -OutFile $out
          } else {
            Copy-Item -LiteralPath (Join-Path $source $Name) -Destination $out
          }
        } catch {
          Fail "could not download $source/$Name; is polars $version released for ${target}? ($($_.Exception.Message))"
        }
        $out
      }

      $archive = "polars-cli-$target.zip"
      Say "Downloading polars $version for $target"
      $sums = Fetch 'SHA256SUMS'
      $zip = Fetch $archive

      $expected = $null
      foreach ($line in Get-Content -LiteralPath $sums) {
        $parts = $line -split '\s+', 2
        if ($parts.Count -eq 2 -and ($parts[1] -eq $archive -or $parts[1] -eq "*$archive")) { $expected = $parts[0].ToLower() }
      }
      if (-not $expected) { Fail "SHA256SUMS lists no $archive" }
      $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLower()
      if ($actual -ne $expected) { Fail "checksum mismatch for ${archive}: expected $expected, got $actual" }

      Expand-Archive -LiteralPath $zip -DestinationPath $tmp
      $new = Join-Path $tmp "polars-cli-$target\polars.exe"
      if (-not (Test-Path -LiteralPath $new)) { Fail "$archive holds no polars-cli-$target\polars.exe" }

      # Run it before installing: catches a missing CPU feature.
      $reported = & $new --version 2>&1 | Out-String
      if ($LASTEXITCODE -eq -1073741795) {
        Fail 'this CPU lacks an instruction polars needs (AVX2, FMA or BMI2 on x86-64)' 3
      }
      if ($LASTEXITCODE -ne 0) { Fail "polars $version does not run here: $($reported.Trim())" }
      $reported = $reported.Trim()
      if ($reported -ne "polars $version" -and -not $reported.StartsWith("polars $version ")) {
        Fail "the download reports '$reported', not polars $version"
      }

      # Install, one installer at a time. Where Windows refuses to replace a running polars.exe, it can
      # still be renamed.
      New-Item -ItemType Directory -Force -Path $installDir | Out-Null
      $lock = [System.Threading.Mutex]::new($false, 'Local\polars-cli-install')
      try {
        try { [void] $lock.WaitOne() } catch [System.Threading.AbandonedMutexException] { }
        $id = [guid]::NewGuid().ToString('N')
        $staged = Join-Path $installDir ".polars.$id.new.exe"
        $old = Join-Path $installDir ".polars.$id.old.exe"
        try {
          Copy-Item -LiteralPath $new -Destination $staged
          # Again: another tool may have installed polars.exe during the download.
          Assert-Ours
          # The receipt names the old and the new polars.exe during the move: whichever an interruption
          # leaves is ours. Then only the new one.
          $added = "$(Get-Sha256 $staged) $dest"
          $installed = if (Test-Path -LiteralPath $dest) { "$(Get-Sha256 $dest) $dest" } else { '' }
          $recorded = Write-Receipt $added $installed
          try {
            if (Test-Path -LiteralPath $dest) {
              try {
                # With a backup: without one, a failure halfway can lose the old file.
                [System.IO.File]::Replace($staged, $dest, $old)
              } catch {
                if (Test-Path -LiteralPath $dest) { Move-Item -LiteralPath $dest -Destination $old }
                Move-Item -LiteralPath $staged -Destination $dest
              }
            } else {
              Move-Item -LiteralPath $staged -Destination $dest
            }
          } catch {
            $why = $_.Exception.Message
            if (-not (Test-Path -LiteralPath $dest) -and (Test-Path -LiteralPath $old)) { Move-Item -LiteralPath $old -Destination $dest }
            Fail "could not replace ${dest}: $why"
          }
          if ($recorded) {
            [void] (Write-Receipt $added '')
          } else {
            Say "warning: could not write $receipt; the next install will ask for POLARS_CLI_FORCE=1"
          }
        } finally {
          Remove-Item -LiteralPath $staged -Force -ErrorAction SilentlyContinue
        }
        # Only now that $dest is in place. One that still runs stays until the next install.
        Get-ChildItem -LiteralPath $installDir -Filter '.polars.*.old.exe' -File -Force |
          Where-Object { $_.Name -match '^\.polars\.[0-9a-f]{32}\.old\.exe$' } |
          Remove-Item -Force -ErrorAction SilentlyContinue
      } finally {
        $lock.ReleaseMutex()
        $lock.Dispose()
      }
    } finally {
      Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    Say "polars $version installed to $dest ($target, sha256 verified)"

    # PATH. The user's PATH is read raw, so entries such as %USERPROFILE%\bin stay unexpanded.
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
    $userPath = [string] $key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $entries = ($userPath + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')) -split ';' |
      ForEach-Object { [Environment]::ExpandEnvironmentVariables($_).TrimEnd('\') }
    if ($entries -contains $installDir) {
      $first = Get-Command polars -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
      if ($first -and $first.Source -ne $dest) { Say "warning: 'polars' runs $($first.Source), which comes first on PATH" }
    } elseif ($env:POLARS_CLI_MODIFY_PATH -eq '1') {
      try {
        $writable = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
        # Read again just before the write; the entries and the kind of value stay as they are.
        $userPath = [string] $writable.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
        $kind = if ($writable.GetValueNames() -contains 'Path') { $writable.GetValueKind('Path') } else { 'ExpandString' }
        $newPath = if ($userPath) { "$installDir;$userPath" } else { $installDir }
        $writable.SetValue('Path', $newPath, $kind)
        $writable.Close()
        # Clearing a variable that does not exist changes nothing, but tells Windows the environment
        # changed, so new terminals see the new PATH.
        [Environment]::SetEnvironmentVariable("POLARS_CLI_$([guid]::NewGuid().ToString('N'))", [NullString]::Value, 'User')
        $env:Path = "$installDir;$env:Path"
        Say "Added $installDir to your PATH; new terminals will find polars"
      } catch {
        Say "warning: could not change your PATH ($($_.Exception.Message)); add $installDir to it in Windows settings"
      }
    } else {
      Say "To use it now: `$env:Path = '$($installDir.Replace("'", "''"));' + `$env:Path"
      Say 'To keep it, install again with $env:POLARS_CLI_MODIFY_PATH = "1".'
    }
    $key.Close()
    Say 'Then try: polars -c "SELECT 42 AS answer"'
  }

  try {
    Install-PolarsCli
  } catch {
    $code = $_.Exception.Data['ExitCode']
    if ($null -eq $code) { $code = 1 }
    if ($PSCommandPath) {
      [Console]::Error.WriteLine($_.Exception.Message)
      exit $code
    }
    throw $_.Exception.Message
  }
}
