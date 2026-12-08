param(
    [string]$HostAlias = "oscar-transfer",
    [string]$RemoteDir = "~/projects/PLUSD",
    [switch]$IncludeVjepa
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot

foreach ($command in 'ssh', 'tar.exe') {
    if (-not (Get-Command $command -CommandType Application -ErrorAction SilentlyContinue)) {
        throw "Required command '$command' was not found. Install Windows OpenSSH Client and make sure tar.exe is on PATH."
    }
}
$ssh = (Get-Command ssh -CommandType Application).Source
$tar = (Get-Command tar.exe -CommandType Application).Source

$paths = @(
    'scripts'
    'oscar'
    'data/models/quadruped_reward_v3'
    'data/assets/held_out_menagerie'
    'data/assets/mujoco_menagerie'
)
if ($IncludeVjepa) {
    $paths += 'models/vjepa2-vitl-fpc64-256'
}
foreach ($path in $paths) {
    if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $path) -PathType Container)) {
        throw "Required local directory is missing: $path (under $repoRoot)"
    }
}

if ($HostAlias -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$') {
    throw "Specify an SSH host alias or user@hostname for -HostAlias."
}
if ($RemoteDir -notmatch '^(~/|/).+' -or $RemoteDir -match '[\x00\r\n]') {
    throw "Specify a remote directory beginning with ~/ or /."
}

function Quote-RemoteArgument([string]$Value) {
    return "'" + $Value.Replace("'", "'\''") + "'"
}

if ($RemoteDir.StartsWith('~/')) {
    $remotePath = '"$HOME"/' + (Quote-RemoteArgument $RemoteDir.Substring(2))
} else {
    $remotePath = Quote-RemoteArgument $RemoteDir
}

# Windows PowerShell 5.1 converts native pipeline output to text. Connect
# the two native processes by their raw streams to preserve the gzip bytes.
function Start-NativeProcess {
    param(
        [string]$FilePath,
        [string[]]$NativeArguments,
        [switch]$PipeInput,
        [switch]$PipeOutput
    )
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $FilePath
    $info.UseShellExecute = $false
    $info.RedirectStandardInput = [bool]$PipeInput
    $info.RedirectStandardOutput = [bool]$PipeOutput
    $info.Arguments = ($NativeArguments | ForEach-Object {
        # Escape quotes and trailing backslashes for Windows argv parsing.
        '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"'
    }) -join ' '
    return [System.Diagnostics.Process]::Start($info)
}

$sshArguments = @('-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', $HostAlias)
$sshHelp = "Run the one-time SSH key install in README_OSCAR.md, connect to the Brown VPN or campus network, and test 'ssh -o BatchMode=yes $HostAlias true'."
$probe = Start-NativeProcess -FilePath $ssh -NativeArguments ($sshArguments + 'true')
try {
    $probe.WaitForExit()
    if ($probe.ExitCode -ne 0) {
        throw "SSH connection to $HostAlias failed (exit $($probe.ExitCode)). $sshHelp"
    }
} finally {
    $probe.Dispose()
}

$remoteCommand = "mkdir -p -- $remotePath"
if ($IncludeVjepa) {
    # Set up the scratch link before the first upload; keep any existing directory.
    $scratchModels = '"/oscar/scratch/$USER/plusd/models"'
    $remoteCommand += " && { if [ ! -e $remotePath/models ] && [ ! -L $remotePath/models ]; then mkdir -p -- $scratchModels && ln -sT -- $scratchModels $remotePath/models; fi; }"
}
$remoteCommand += " && tar --keep-directory-symlink -xzf - -C $remotePath && chmod +x -- $remotePath/oscar/*.sh"
$tarArguments = @('-C', $repoRoot, '--exclude=__pycache__', '--exclude=*.pyc', '-czf', '-') + $paths

Write-Host "Uploading PLUSD to $HostAlias at $RemoteDir"
$receiver = $null
$archive = $null
try {
    $receiver = Start-NativeProcess -FilePath $ssh -NativeArguments ($sshArguments + $remoteCommand) -PipeInput
    $archive = Start-NativeProcess -FilePath $tar -NativeArguments $tarArguments -PipeOutput
    $copyError = $null
    try {
        $archive.StandardOutput.BaseStream.CopyTo($receiver.StandardInput.BaseStream)
    } catch {
        $copyError = $_
    } finally {
        $receiver.StandardInput.BaseStream.Close()
        $archive.StandardOutput.BaseStream.Close()
    }
    $receiver.WaitForExit()
    $archive.WaitForExit()
    if ($receiver.ExitCode -eq 255) {
        throw "SSH upload to $HostAlias failed (exit 255). $sshHelp"
    }
    if ($receiver.ExitCode -ne 0) {
        throw "Remote extraction or chmod failed (exit $($receiver.ExitCode)). Check the SSH output, destination permissions, and OSCAR quota, then rerun the sync."
    }
    if ($archive.ExitCode -ne 0) {
        throw "Local tar failed (exit $($archive.ExitCode)). Check the tar output and rerun the sync."
    }
    if ($copyError) {
        throw $copyError
    }
} finally {
    foreach ($process in $archive, $receiver) {
        if ($null -ne $process) {
            if (-not $process.HasExited) {
                $process.Kill()
            }
            $process.Dispose()
        }
    }
}
Write-Host "Upload complete. OSCAR shell scripts are executable."
