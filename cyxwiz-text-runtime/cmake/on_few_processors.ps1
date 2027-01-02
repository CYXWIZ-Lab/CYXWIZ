# Runs a command on a few of the processors this process may use:
#   on_few_processors.ps1 <how many> <command> <arguments...>
# All that the command starts is held to the same ones, whatever number of jobs it believes it may run.
$count = [int]$args[0]
$command = [string]$args[1]
$rest = @($args | Select-Object -Skip 2)

$me = [System.Diagnostics.Process]::GetCurrentProcess()
$allowed = $me.ProcessorAffinity.ToInt64()
$mask = [int64]0
$taken = 0
for ($processor = 0; $processor -lt 64 -and $taken -lt $count; ++$processor) {
    $bit = [int64]1 -shl $processor
    if (($allowed -band $bit) -ne 0) { $mask = $mask -bor $bit; ++$taken }
}
# A computer with more than 64 processors may say that none is allowed: then the command runs on all
if ($mask -ne 0) {
    $me.ProcessorAffinity = [IntPtr]$mask
    Write-Output ('Held to {0} of the computer''s processors (mask {1:X})' -f $taken, $mask)
} else {
    Write-Output 'Not held to a few processors: this system does not tell which ones may be used'
}
# MSBuild hands work to processes that an earlier build left waiting, and those are not held. With this it takes and leaves none
$env:MSBUILDDISABLENODEREUSE = '1'
# A command that cannot be started has no exit code of its own, and without one this script would end as if it had gone well
$global:LASTEXITCODE = $null
try {
    & $command @rest
} catch {
    Write-Output ('{0} cannot be started: {1}' -f $command, $_.Exception.Message)
    exit 1
}
if ($null -eq $LASTEXITCODE) { exit 1 }
exit $LASTEXITCODE
