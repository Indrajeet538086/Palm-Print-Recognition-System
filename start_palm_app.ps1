# One-click launcher: WSL -> Windows camera stream server -> palm app (in WSL).
# The camera server is stopped again when the app window is closed.
$ErrorActionPreference = 'Stop'
$root   = Split-Path -Parent $MyInvocation.MyCommand.Path
$py     = Join-Path $root '..\venv\Scripts\python.exe'
$server = Join-Path $root 'camera_stream_server.py'
$port   = 8554

# 1) Make sure WSL is running (creates the WSL network adapter the server binds to).
wsl -e true | Out-Null

# 2) Start the camera server if it is not already listening.
$srvProc = $null
if (-not (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
    $srvProc = Start-Process -FilePath $py -ArgumentList "`"$server`"" -WindowStyle Hidden -PassThru
    $deadline = (Get-Date).AddSeconds(30)
    while (-not (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
        if ((Get-Date) -gt $deadline) { throw "Camera server did not start within 30 seconds." }
        Start-Sleep -Milliseconds 300
    }
}

# 3) Run the app in WSL (window appears through WSLg). Blocks until the window is closed.
try {
    wsl -e bash /home/singh/projects/palm_realtime/run.sh
}
finally {
    # 4) Release the camera again.
    if ($srvProc) { taskkill /PID $srvProc.Id /T /F | Out-Null }   # kill stub AND its child interpreter
}


