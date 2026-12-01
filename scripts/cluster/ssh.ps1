<#
.SYNOPSIS
Run a command on a cluster instance over SSH using Git's ssh-agent socket when present.
.EXAMPLE
.\scripts\cluster\ssh.ps1 <port-3> "mx-smi -L"
#>
param(
    [Parameter(Mandatory = $true)][int]$Port,
    [Parameter(Mandatory = $true)][string]$Cmd
)

$gitSock = "$env:USERPROFILE\.ssh\git-agent.sock"
if (Test-Path $gitSock) {
    $env:SSH_AUTH_SOCK = "/c/Users/$env:USERNAME/.ssh/git-agent.sock"
}
$env:R_PORT = "$Port"
$env:R_CMD = $Cmd
& "C:\Program Files\Git\bin\bash.exe" -c '/usr/bin/ssh -o StrictHostKeyChecking=no -o ClearAllForwardings=yes -o BatchMode=yes -p "$R_PORT" root@ssh-gateway.invalid "$R_CMD"'
