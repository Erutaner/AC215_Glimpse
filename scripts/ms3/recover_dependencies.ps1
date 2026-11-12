param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('transformers', 'pyarrow')]
    [string]$Package,
    [ValidatePattern('^[a-z0-9-]+$')]
    [string]$Attempt = 'initial',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
Set-Location -LiteralPath $repo
$reportRoot = Join-Path $repo 'reports/ms3/2026-11-11/dependency-recovery'
$config = Get-Content -LiteralPath (Join-Path $reportRoot 'config.json') -Raw | ConvertFrom-Json
if ($config.Python -ne (Join-Path $repo '.venv/Scripts/python.exe')) {
    throw 'The configured Python path does not match this checkout.'
}
$env:UV_CACHE_DIR = $config.Cache
$env:UV_CONCURRENT_DOWNLOADS = '1'
$env:UV_CONCURRENT_INSTALLS = '1'
$env:PYTHONUTF8 = '1'
$uv = (Get-Command uv -ErrorAction Stop).Source
$prefix = "$Package-$Attempt"
if ($DryRun) { $prefix += '-dry-run' }
$stdout = Join-Path $reportRoot "$prefix.stdout.log"
$stderr = Join-Path $reportRoot "$prefix.stderr.log"
$memoryLog = Join-Path $reportRoot "$prefix-memory.jsonl"
$resultPath = Join-Path $reportRoot "$prefix-result.json"
$marker = Join-Path $reportRoot "$prefix-attempt.started"
if (Test-Path -LiteralPath $marker) {
    throw 'An attempt is already recorded. This recovery does not retry automatically.'
}

function Read-MemorySample($Installer) {
    $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    if ([double]$mem.CommitLimit -le 0) { throw 'Windows commit counters unavailable.' }
    $sample = [ordered]@{
        Time = Get-Date -Format o
        AvailableBytes = [long]$mem.AvailableBytes
        CommittedBytes = [long]$mem.CommittedBytes
        CommitLimitBytes = [long]$mem.CommitLimit
        CommitFraction = [double]$mem.CommittedBytes / [double]$mem.CommitLimit
        InstallerPid = $null
        InstallerWorkingSetBytes = $null
        InstallerPrivateBytes = $null
        InstallerPeakWorkingSetBytes = $null
        InstallerPeakPagedBytes = $null
    }
    if ($null -ne $Installer) {
        $Installer.Refresh()
        $sample.InstallerPid = $Installer.Id
        if (!$Installer.HasExited) {
            $sample.InstallerWorkingSetBytes = $Installer.WorkingSet64
            $sample.InstallerPrivateBytes = $Installer.PrivateMemorySize64
            $sample.InstallerPeakWorkingSetBytes = $Installer.PeakWorkingSet64
            $sample.InstallerPeakPagedBytes = $Installer.PeakPagedMemorySize64
        }
    }
    $sample | ConvertTo-Json -Compress | Add-Content -LiteralPath $memoryLog -Encoding UTF8
    return [pscustomobject]$sample
}

function Exceeds-Limits($Sample) {
    return ($Sample.AvailableBytes -lt [long]$config.MinimumAvailableBytes -or
            $Sample.CommitFraction -gt [double]$config.MaximumCommitFraction)
}

$initial = Read-MemorySample $null
if ($initial.AvailableBytes -lt 3GB -or (Exceeds-Limits $initial)) {
    @{Status='not_started_memory_limit';Sample=$initial} | ConvertTo-Json -Depth 4 |
        Set-Content -LiteralPath $resultPath -Encoding UTF8
    Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 10 ProcessName,Id,WorkingSet64
    throw 'Preflight requires at least 3 GiB available RAM and commit utilization at most 90 percent.'
}
# Start-Process flattens ArgumentList. Use checkout-relative paths without spaces.
$arguments = @('pip', 'install', '--python', '.venv/Scripts/python.exe',
    '--link-mode', 'copy', '--constraint', 'tmp/ms3-compatible-constraints.txt')
if ($Package -eq 'transformers') {
    $arguments += @('transformers==4.47.1', 'huggingface_hub==0.36.2')
} else {
    $arguments += @('pyarrow==21.0.0', 'huggingface_hub==0.36.2')
}
if ($DryRun) { $arguments += @('--dry-run', '--verbose') }
$resolvedPython = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').ProviderPath
$resolvedConstraints = (Resolve-Path -LiteralPath 'tmp/ms3-compatible-constraints.txt').ProviderPath
if ($resolvedPython -ne [IO.Path]::GetFullPath($config.Python) -or
    $resolvedConstraints -ne [IO.Path]::GetFullPath($config.Constraints)) {
    throw 'Resolved paths differ from the preserved recovery configuration.'
}
@{Executable=$uv;Arguments=$arguments;Cache=$config.Cache;WorkingDirectory=$repo;
    ResolvedPython=$resolvedPython;ResolvedConstraints=$resolvedConstraints;StartTime=(Get-Date -Format o)} |
    ConvertTo-Json | Set-Content -LiteralPath $marker -Encoding UTF8
$installer = $null
$status = 'failed'
$failure = $null
$exitCode = $null
$started = Get-Date
try {
    $installer = Start-Process -FilePath $uv -ArgumentList $arguments -WorkingDirectory $repo `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    # Retain the process handle before Refresh/HasExited so Windows PowerShell
    # can still retrieve the exit code after a short-lived command completes.
    $processHandle = $installer.Handle
    while ($true) {
        $sample = Read-MemorySample $installer
        if (Exceeds-Limits $sample) {
            $status = 'stopped_memory_limit'
            if (!$installer.HasExited) { Stop-Process -Id $installer.Id -Force }
            break
        }
        if ($installer.HasExited) { break }
        Start-Sleep -Seconds 2
    }
    $installer.WaitForExit()
    $exitCode = $installer.ExitCode
    if ($status -ne 'stopped_memory_limit' -and $exitCode -eq 0) { $status = 'succeeded' }
} catch {
    $failure = $_.Exception.Message
    if ($null -ne $installer -and !$installer.HasExited) {
        Stop-Process -Id $installer.Id -Force
    }
} finally {
    $result = [ordered]@{Package=$Package;Status=$status;ExitCode=$exitCode;Failure=$failure;
        Started=$started.ToString('o');Finished=(Get-Date -Format o);Cache=$config.Cache;
        Stdout=$stdout;Stderr=$stderr;MemoryLog=$memoryLog}
    $result | ConvertTo-Json | Set-Content -LiteralPath $resultPath -Encoding UTF8
    $result | ConvertTo-Json
}
if ($status -ne 'succeeded') { exit 1 }
