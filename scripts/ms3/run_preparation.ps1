param(
 [Parameter(Mandatory=$true)][ValidateSet('tokenizer','assets','coco','smoke')][string]$Task,
 [string]$Model='clip-vit-b32',
 [int]$BatchSize=8
)
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
Set-Location -LiteralPath $repo
$reportRoot=Join-Path $repo 'reports/ms3/2026-11-11/resumed'
New-Item -ItemType Directory -Path $reportRoot -Force | Out-Null
$config=[pscustomobject]@{MinimumAvailableBytes=1GB;MaximumCommitFraction=0.90}
$name=$Task
if($Task -eq 'smoke'){$name="$Task-$Model-b$BatchSize"}
$memoryLog=Join-Path $reportRoot "$name-memory.jsonl"
if(Test-Path -LiteralPath (Join-Path $reportRoot "$name-result.json")){throw 'This task record already exists.'}
$env:PYTHONUTF8='1'
$env:HF_HOME=Join-Path $repo '.cache/huggingface'
$env:HF_HUB_DISABLE_XET='1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
if($Task -eq 'smoke'){$env:HF_HUB_OFFLINE='1'}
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
        $sample.ChildProcesses = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($Installer.Id)" |
            Select-Object ProcessId,Name,WorkingSetSize,PrivatePageCount)
        $Installer.Refresh()
        $sample.InstallerPid = $Installer.Id
        if (!$Installer.HasExited) {
            $sample.InstallerWorkingSetBytes = $Installer.WorkingSet64
            $sample.InstallerPrivateBytes = $Installer.PrivateMemorySize64
            $sample.InstallerPeakWorkingSetBytes = $Installer.PeakWorkingSet64
            $sample.InstallerPeakPagedBytes = $Installer.PeakPagedMemorySize64
        }
    }
    $gpu = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits
    $sample.GpuMemoryMiB = $gpu
    $sample | ConvertTo-Json -Compress | Add-Content -LiteralPath $memoryLog -Encoding UTF8
    return [pscustomobject]$sample
}

function Exceeds-Limits($Sample) {
    return ($Sample.AvailableBytes -lt [long]$config.MinimumAvailableBytes -or
            $Sample.CommitFraction -gt [double]$config.MaximumCommitFraction)
}


$initial=Read-MemorySample $null
if($initial.AvailableBytes -lt 3GB -or (Exceeds-Limits $initial)){throw 'Preflight needs 3 GiB available RAM and commit at most 90 percent.'}
$arguments=@('scripts/ms3/preparation_task.py',$Task)
if($Task -eq 'smoke'){$arguments=@('scripts/ms3/smoke.py','--model',$Model,'--batch-size',"$BatchSize",'--out-dir',"reports/ms3/2026-11-11/resumed/$Model")}
$stdout=Join-Path $reportRoot "$name.stdout.log"
$stderr=Join-Path $reportRoot "$name.stderr.log"
$process=$null
$status='failed'
$failure=$null
$exitCode=$null
try {
 $process=Start-Process -FilePath '.venv/Scripts/python.exe' -ArgumentList $arguments -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
 $handle=$process.Handle
 while($true){
  $sample=Read-MemorySample $process
  if(Exceeds-Limits $sample){
   $status='stopped_memory_limit'
   foreach($child in $sample.ChildProcesses){Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue}
   if(!$process.HasExited){Stop-Process -Id $process.Id -Force}
   break
  }
  if($process.HasExited){break}
  Start-Sleep -Seconds 2
 }
 $process.WaitForExit()
 $exitCode=$process.ExitCode
 if($status -ne 'stopped_memory_limit' -and $exitCode -eq 0){$status='succeeded'}
} catch {
 $failure=$_.Exception.Message
 if($null -ne $process -and !$process.HasExited){
  Get-CimInstance Win32_Process -Filter "ParentProcessId=$($process.Id)" |
   ForEach-Object {Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue}
  Stop-Process -Id $process.Id -Force
 }
} finally {
 @{Status=$status;ExitCode=$exitCode;Failure=$failure;Arguments=$arguments;Finished=(Get-Date -Format o)} | ConvertTo-Json | Set-Content (Join-Path $reportRoot "$name-result.json") -Encoding UTF8
}
Get-Content (Join-Path $reportRoot "$name-result.json")
if($status -ne 'succeeded'){exit 1}
