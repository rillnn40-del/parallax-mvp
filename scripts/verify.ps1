$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath "$RepoRoot"

Write-Host "==> [Parallax Verify] Workspace: $RepoRoot" -ForegroundColor Cyan

# 1. Ensure Node >= 22.19.0 and pnpm are active (handles non-elevated Windows shells via NVM_HOME)
function Ensure-Node22AndPnpm {
  $needFallback = $false
  $nodeCmd = Get-Command node -ErrorAction SilentlyContinue
  if (-not $nodeCmd) {
    $needFallback = $true
  } else {
    $verRaw = (& node -v 2>$null).Trim().TrimStart("v")
    $major = [int]($verRaw.Split(".")[0])
    if ($major -lt 22) {
      $needFallback = $true
    }
  }

  $pnpmCmd = Get-Command pnpm -ErrorAction SilentlyContinue
  if (-not $pnpmCmd) {
    $needFallback = $true
  }

  if ($needFallback) {
    $nvmrcFile = Join-Path $RepoRoot ".nvmrc"
    $targetVer = if (Test-Path -LiteralPath $nvmrcFile) { (Get-Content -LiteralPath $nvmrcFile -TotalCount 1).Trim() } else { "22.23.5" }
    $candidates = @()
    if ($env:NVM_HOME) {
      $candidates += (Join-Path $env:NVM_HOME "v$targetVer")
    }

    foreach ($dir in $candidates) {
      if (Test-Path -LiteralPath (Join-Path $dir "node.exe")) {
        $env:PATH = "$dir;$env:PATH"
        break
      }
    }
  }

  $activeNode = (& node -v).Trim()
  $activePnpm = (& pnpm -v).Trim()
  $activeMajor = [int]($activeNode.TrimStart("v").Split(".")[0])
  if ($activeMajor -lt 22) {
    throw "Node >= 22.19.0 is required, but found $activeNode."
  }
  Write-Host "==> [1/5] Toolchain OK: node $activeNode, pnpm $activePnpm" -ForegroundColor Green
}

Ensure-Node22AndPnpm

# 2. Typecheck across all workspaces
Write-Host "==> [2/5] Running workspace typecheck..." -ForegroundColor Cyan
& pnpm typecheck
if ($LASTEXITCODE -ne 0) { throw "pnpm typecheck failed with exit code $LASTEXITCODE" }

# 3. Zero-warning lint
Write-Host "==> [3/5] Running oxlint (--deny-warnings)..." -ForegroundColor Cyan
& pnpm lint
if ($LASTEXITCODE -ne 0) { throw "pnpm lint failed with exit code $LASTEXITCODE" }

# 4. Unit & route integration tests
Write-Host "==> [4/5] Running Vitest suite..." -ForegroundColor Cyan
& pnpm test
if ($LASTEXITCODE -ne 0) { throw "pnpm test failed with exit code $LASTEXITCODE" }

# 5. Production build + deterministic 3D isolation & bundle check
Write-Host "==> [5/5] Running production build & 3D boundary audit..." -ForegroundColor Cyan
& pnpm build
if ($LASTEXITCODE -ne 0) { throw "pnpm build failed with exit code $LASTEXITCODE" }

$webSrcDir = Join-Path $RepoRoot "apps\web\src"
$threeImportPattern = '(?:from\s+["''](?:three|@react-three/)|import\s*\(\s*["''](?:three|@react-three/))'
$webFiles = Get-ChildItem -LiteralPath $webSrcDir -Recurse -File -Include *.ts, *.tsx
foreach ($file in $webFiles) {
  $rel = $file.FullName.Substring($webSrcDir.Length).TrimStart("\", "/").Replace("\", "/")
  $isAllowed3dZone = $rel.StartsWith("features/landing-3d/") -or $rel.StartsWith("features/memory-3d/")
  if (-not $isAllowed3dZone) {
    $content = [System.IO.File]::ReadAllText($file.FullName)
    if ($content -match $threeImportPattern) {
      throw "[3D Boundary Violation] Forbidden three/@react-three import in apps/web/src/$rel. Allowed only in features/landing-3d/** and features/memory-3d/**."
    }
  }
}

$distIndex = Join-Path $RepoRoot "apps\web\dist\index.html"
if (-not (Test-Path -LiteralPath $distIndex)) {
  throw "Missing build output: $distIndex"
}
$indexHtml = [System.IO.File]::ReadAllText($distIndex)
$scriptMatches = [regex]::Matches($indexHtml, '<script[^>]+src=["'']([^"'']+\.js)["'']')
foreach ($m in $scriptMatches) {
  $assetRel = $m.Groups[1].Value.TrimStart("/")
  $assetPath = Join-Path (Join-Path $RepoRoot "apps\web\dist") ($assetRel.Replace("/", "\"))
  if (Test-Path -LiteralPath $assetPath) {
    $jsContent = [System.IO.File]::ReadAllText($assetPath)
    if ($jsContent.Contains("WebGLRenderer") -and $jsContent.Contains("PerspectiveCamera")) {
      throw "[3D Bundle Leak] Entry bundle $assetRel contains Three.js runtime symbols! /app initial load must remain 0 KB Three.js."
    }
  }
}
Write-Host "==> [5/5] 3D source & entry-chunk isolation verified." -ForegroundColor Green

Write-Host "==> [PASS] All Parallax verification gates succeeded." -ForegroundColor Green
