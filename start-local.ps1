#Requires -Version 7.0
[CmdletBinding()]
param([switch]$OpenBrowser)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $IsWindows) { throw '此脚本适用于 Windows PowerShell 7。' }

$projectRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$frontendRoot = Join-Path $projectRoot 'frontend'
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$vitePath = Join-Path $frontendRoot 'node_modules/vite/bin/vite.js'
$logRoot = Join-Path $projectRoot 'artifacts/local-services'
$apiUrl = 'http://127.0.0.1:5000/api/status'
$frontendUrl = 'http://127.0.0.1:5173/'
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$launcherLog = Join-Path $logRoot "launcher-$runStamp.log"

function Write-ServiceMessage([string]$Message) {
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Add-Content -LiteralPath $launcherLog -Value $line -Encoding utf8
    Write-Host $Message
}

function Test-ServiceHealth([string]$Name) {
    try {
        if ($Name -eq 'api') {
            $status = Invoke-RestMethod -Uri $apiUrl -TimeoutSec 5
            $fields = @($status.PSObject.Properties.Name)
            return $status.status -eq 'ok' -and
                ('active_tasks' -in $fields) -and
                ('cuda_available' -in $fields) -and
                ('pipeline_loaded' -in $fields)
        }
        $response = Invoke-WebRequest -Uri $frontendUrl -TimeoutSec 5
        return $response.StatusCode -eq 200 -and
            $response.Content.Contains('尘拂光回 | PhotoRevival') -and
            $response.Content.Contains('/src/main.tsx') -and
            $response.Content.Contains('/@vite/client')
    } catch {
        return $false
    }
}

function Get-PortOwners([int]$Port) {
    @(Get-NetTCPConnection -State Listen -ErrorAction Stop |
        Where-Object LocalPort -eq $Port |
        Select-Object -ExpandProperty OwningProcess -Unique)
}

function Test-PortAvailability([string]$Name, [int]$Port) {
    $owners = @(Get-PortOwners $Port)
    if ($owners.Count -eq 0) { return $false }
    if (-not (Test-ServiceHealth $Name)) {
        throw "端口 $Port 被占用，响应无法确认为健康的 PhotoRevival 服务。占用进程：$($owners -join ', ')。请检查该服务或端口配置。脚本保留现有进程。"
    }
    Write-ServiceMessage "复用 $Name 服务，端口 $Port，进程 $($owners -join ', ')。"
    return $true
}

function Start-LocalService([string]$Name, [string]$Executable, [string[]]$Arguments, [string]$Directory, [int]$Port) {
    if (@(Get-PortOwners $Port).Count -gt 0) {
        if (Test-PortAvailability $Name $Port) { return }
    }
    $stdout = Join-Path $logRoot "$Name-$runStamp.stdout.log"
    $stderr = Join-Path $logRoot "$Name-$runStamp.stderr.log"
    $process = Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $Directory -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    Write-ServiceMessage "启动 $Name 服务，启动进程 $($process.Id)，日志 $stdout 与 $stderr。"
    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    do {
        if (Test-ServiceHealth $Name) {
            Write-ServiceMessage "$Name 服务健康，端口 $Port，进程 $(@(Get-PortOwners $Port) -join ', ')。"
            return
        }
        $process.Refresh()
        if ($process.HasExited) { throw "$Name 启动进程退出，退出码 $($process.ExitCode)。请查看 $stderr。" }
        Start-Sleep -Milliseconds 500
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "$Name 在 45 秒内未返回健康响应。进程保留，请查看 $stdout 和 $stderr。"
}

try {
    if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) { throw "缺少项目 Python：$pythonPath。请按项目 README 安装 Python 环境。" }
    if (-not (Test-Path -LiteralPath $vitePath -PathType Leaf)) { throw "缺少前端 Vite 依赖。请在 $frontendRoot 执行 npm.cmd ci。" }
    foreach ($dependency in @('react', 'react-dom', 'antd')) {
        if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot "node_modules/$dependency/package.json") -PathType Leaf)) {
            throw "缺少前端依赖 $dependency。请在 $frontendRoot 执行 npm.cmd ci。"
        }
    }
    $nodeCommand = Get-Command node -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $nodeCommand) { throw '未找到 Node.js。请配置可用的 node 命令。' }
    $nodePath = $nodeCommand.Source
    $nodeVersion = & $nodePath --version
    if ($LASTEXITCODE -ne 0) { throw 'Node.js 无法运行。' }
    $dependencyCheck = 'import importlib.util, sys; names=["photo_revival.api.server","flask","flask_cors","PIL","torch","cv2"]; missing=[n for n in names if importlib.util.find_spec(n) is None]; print(", ".join(missing)); sys.exit(bool(missing))'
    $missingModules = & $pythonPath -c $dependencyCheck 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Python 依赖检查失败：$missingModules。请按项目 README 安装依赖。" }
    Write-ServiceMessage "项目：$projectRoot；Node.js：$nodeVersion。"

    $apiReused = Test-PortAvailability 'api' 5000
    $frontendReused = Test-PortAvailability 'frontend' 5173
    if (-not $apiReused) { Start-LocalService 'api' $pythonPath @('-u', '-m', 'photo_revival.api.server') $projectRoot 5000 }
    if (-not $frontendReused) { Start-LocalService 'frontend' $nodePath @(('"' + $vitePath + '"'), '--host', '127.0.0.1', '--port', '5173', '--strictPort') $frontendRoot 5173 }

    $modelAssets = @(
        (Join-Path $projectRoot 'artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json'),
        (Join-Path $projectRoot 'models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt')
    )
    $missingAssets = @($modelAssets | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
    if ($missingAssets.Count -gt 0) {
        Write-ServiceMessage ('检测与局部修复依赖缺失：' + ($missingAssets -join '；'))
        Write-ServiceMessage '当前可使用仅增强流程；检测与局部修复需要上述配置及权重。服务状态不代表模型可用性。'
    }
    Write-ServiceMessage "界面：$frontendUrl"
    Write-ServiceMessage "服务状态：$apiUrl"
    Write-ServiceMessage "启动日志：$launcherLog"
    if ($OpenBrowser) { Start-Process $frontendUrl }
} catch {
    Write-ServiceMessage ('启动检查失败：' + $_.Exception.Message)
    throw
}
