<#
.SYNOPSIS
Run a command on a cluster instance over SSH using Git's ssh-agent socket when present.
.EXAMPLE
.\scripts\cluster\ssh.ps1 <port> "mx-smi -L"
#>
param(
    [Parameter(Mandatory = $true)][int]$Port,
    [Parameter(Mandatory = $true)][string]$Cmd
)

$gitSock = "$env:USERPROFILE\.ssh\git-agent.sock"
if (Test-Path $gitSock) {
    $env:SSH_AUTH_SOCK = "/c/Users/$env:USERNAME/.ssh/git-agent.sock"
}
# The SSH gateway is private, so it lives in the git-ignored .env (.env.example lists it).
$envFile = Join-Path $PSScriptRoot "../../.env"
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
    }
}
if (-not $env:CLUSTER_SSH_HOST) { throw "set CLUSTER_SSH_HOST in .env (see .env.example)" }
$env:R_PORT = "$Port"
$env:R_CMD = $Cmd
& "C:\Program Files\Git\bin\bash.exe" -c '/usr/bin/ssh -o StrictHostKeyChecking=no -o ClearAllForwardings=yes -o BatchMode=yes -p "$R_PORT" "root@$CLUSTER_SSH_HOST" "$R_CMD"'
