# Run in PowerShell. Ctrl+C stops the server and tunnel. Running it again restarts both.
$ErrorActionPreference = 'Stop'

$repoDir = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoDir '.venv_vjepa\Scripts\python.exe'
$serverScript = Join-Path $PSScriptRoot 'server.py'
$binDir = Join-Path $PSScriptRoot 'bin'
$cloudflared = Join-Path $binDir 'cloudflared.exe'
$tokenFile = Join-Path $repoDir 'data\annotations\access_tokens.json'
$downloadUrl = 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe'
$port = 8765

function Test-LocalPort {
    $tcp = [System.Net.Sockets.TcpClient]::new()
    try {
        $connection = $tcp.ConnectAsync('127.0.0.1', $port)
        return ($connection.Wait(200) -and $tcp.Connected)
    }
    catch {
        return $false
    }
    finally {
        $tcp.Dispose()
    }
}

function Enter-Launcher {
    param([int]$TimeoutMs)

    try {
        return $launcherMutex.WaitOne($TimeoutMs)
    }
    catch [System.Threading.AbandonedMutexException] {
        return $true
    }
}

function Stop-Child {
    param([System.Diagnostics.Process]$Process)

    if ($null -eq $Process) { return }
    try {
        if (-not $Process.HasExited) {
            $Process.Kill()
            [void]$Process.WaitForExit(3000)
        }
    }
    catch [System.InvalidOperationException] {
        # The child may have exited after HasExited was checked.
    }
    finally {
        $Process.Dispose()
    }
}

# Coordinate restarts without stopping other processes by name or port.
$stopEvent = [System.Threading.EventWaitHandle]::new(
    $false, [System.Threading.EventResetMode]::ManualReset, 'Local\PLUSD.RemoteAnnotator.Stop.8765'
)
$launcherMutex = [System.Threading.Mutex]::new($false, 'Local\PLUSD.RemoteAnnotator.8765')
$ownsLauncher = $false
$server = $null
$tunnel = $null
$downloadPath = $null
$logDir = $null
$logPaths = @()
$keepLogs = $false

try {
    $ownsLauncher = Enter-Launcher -TimeoutMs 0
    if (-not $ownsLauncher) {
        Write-Host 'Restarting the running PLUSD launcher...'
        [void]$stopEvent.Set()
        $ownsLauncher = Enter-Launcher -TimeoutMs 15000
        if (-not $ownsLauncher) { throw 'The previous launcher did not stop within 15 seconds.' }
    }
    [void]$stopEvent.Reset()

    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python was not found at $python" }
    if (-not (Test-Path -LiteralPath $serverScript -PathType Leaf)) { throw "Server was not found at $serverScript" }
    if (Test-LocalPort) { throw "Port $port is already in use. Stop the process listening on that port first." }
    if (-not (Test-Path -LiteralPath $cloudflared -PathType Leaf)) {
        Write-Host 'Downloading cloudflared...'
        [void](New-Item -ItemType Directory -Path $binDir -Force)
        $downloadPath = Join-Path $binDir ("cloudflared-" + [guid]::NewGuid().ToString('N') + '.download')
        Invoke-WebRequest -Uri $downloadUrl -OutFile $downloadPath -UseBasicParsing -TimeoutSec 60
        Move-Item -LiteralPath $downloadPath -Destination $cloudflared
    }
    if ($stopEvent.WaitOne(0)) { return }

    $logDir = Join-Path ([System.IO.Path]::GetTempPath()) ("plusd-annotator-" + [guid]::NewGuid().ToString('N'))
    [void](New-Item -ItemType Directory -Path $logDir)
    $serverOut = Join-Path $logDir 'server.out.log'
    $serverErr = Join-Path $logDir 'server.err.log'
    $tunnelOut = Join-Path $logDir 'cloudflared.out.log'
    $tunnelErr = Join-Path $logDir 'cloudflared.err.log'
    $logPaths = @($serverOut, $serverErr, $tunnelOut, $tunnelErr)

    $serverArgs = @(('"' + $serverScript + '"'), '--host', '0.0.0.0', '--port', "$port")
    $server = Start-Process -FilePath $python -ArgumentList $serverArgs `
        -WorkingDirectory $repoDir -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $serverOut -RedirectStandardError $serverErr

    $ready = $false
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    while ($timer.Elapsed.TotalSeconds -lt 15) {
        if ($stopEvent.WaitOne(0)) { return }
        if ($server.HasExited) { throw "The annotation server exited. See $serverErr" }
        if (Test-LocalPort) { $ready = $true; break }
        Start-Sleep -Milliseconds 150
    }
    if (-not $ready) { throw "The annotation server did not open port $port within 15 seconds. See $serverErr" }

    $tunnel = Start-Process -FilePath $cloudflared -ArgumentList @('tunnel', '--url', "http://127.0.0.1:$port", '--no-autoupdate') `
        -WorkingDirectory $repoDir -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $tunnelOut -RedirectStandardError $tunnelErr

    $url = $null
    $timer.Restart()
    while ($timer.Elapsed.TotalSeconds -lt 60) {
        if ($stopEvent.WaitOne(0)) { return }
        if ($server.HasExited) { throw "The annotation server exited. See $serverErr" }
        if ($tunnel.HasExited) { throw "Cloudflare Tunnel exited. See $tunnelErr" }
        $tunnelLogs = Get-Content -LiteralPath @($tunnelErr, $tunnelOut) -Raw -ErrorAction SilentlyContinue
        $match = [regex]::Match(($tunnelLogs -join "`n"), 'https://[a-z0-9-]+\.trycloudflare\.com\b')
        if ($match.Success) { $url = $match.Value; break }
        Start-Sleep -Milliseconds 250
    }
    if (-not $url) { throw "Cloudflare Tunnel did not publish a URL within 60 seconds. See $tunnelErr" }

    $tokens = Get-Content -LiteralPath $tokenFile -Raw | ConvertFrom-Json
    foreach ($role in @('ann_01', 'ann_02', 'ann_03', 'admin')) {
        if (-not $tokens.$role) { throw "Missing access code for $role in $tokenFile" }
    }
    Write-Host 'PLUSD HTTPS magic links'
    foreach ($role in @('ann_01', 'ann_02', 'ann_03', 'admin')) {
        $token = [uri]::EscapeDataString($tokens.$role)
        Write-Host "  $role  $url/?token=$token"
    }
    Write-Host "LAN: Open http://<this-PC-LAN-IP>:$port/ and enter your access code."
    Write-Host 'Press Ctrl+C to stop the server and tunnel.'

    while (-not $stopEvent.WaitOne(0)) {
        if ($server.HasExited) { throw "The annotation server exited. See $serverErr" }
        if ($tunnel.HasExited) { throw "Cloudflare Tunnel exited. See $tunnelErr" }
        Start-Sleep -Milliseconds 500
    }
}
catch {
    if ($logDir) {
        $keepLogs = $true
        Write-Host "Logs: $logDir"
    }
    throw
}
finally {
    try {
        Stop-Child $tunnel
    }
    finally {
        try {
            Stop-Child $server
        }
        finally {
            if ($ownsLauncher) { $launcherMutex.ReleaseMutex() }
            $launcherMutex.Dispose()
            $stopEvent.Dispose()
        }
    }
    if ($downloadPath) { Remove-Item -LiteralPath $downloadPath -ErrorAction SilentlyContinue }
    if ($logDir -and -not $keepLogs) {
        foreach ($logPath in $logPaths) {
            Remove-Item -LiteralPath $logPath -ErrorAction SilentlyContinue
        }
        Remove-Item -LiteralPath $logDir -ErrorAction SilentlyContinue
    }
}
