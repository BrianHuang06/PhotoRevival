$ErrorActionPreference = 'Stop'
$projectRoot = 'C:\Users\24211\PycharmProjects\PhotoRevival'
$reportRoot = Join-Path $projectRoot 'artifacts\maintenance\current_scheme_cleanup_20261103'
$manifestPath = Join-Path $reportRoot 'deletion_manifest.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ([IO.Path]::GetFullPath($manifest.root) -ne $projectRoot) { throw 'Unexpected project root' }
if (-not (Test-Path -LiteralPath (Join-Path $reportRoot 'verification_before.json'))) { throw 'Missing successful runtime verification' }
$allowedRoots = @('artifacts\evaluations', 'models\base', 'models\checkpoints', 'models\weights', 'third_party') | ForEach-Object { (Join-Path $projectRoot $_) + '\' }
$protected = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
Get-Content -LiteralPath (Join-Path $reportRoot 'protected_paths.json') -Raw | ConvertFrom-Json | ForEach-Object { [void]$protected.Add($_) }
foreach ($essential in $manifest.essentials) {
    if ((Get-FileHash -LiteralPath $essential.path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $essential.sha256) { throw "Essential changed: $($essential.path)" }
}
$checkedDirectories = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$checkedFiles = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$validated = 0
foreach ($entry in $manifest.files) {
    $absolute = [IO.Path]::GetFullPath($entry.path)
    if (-not ($allowedRoots | Where-Object { $absolute.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) })) { throw "Outside deletion scope: $absolute" }
    if ($absolute.Contains('\.git\') -or $protected.Contains($absolute) -or -not $checkedFiles.Add($absolute)) { throw "Protected or repeated path: $absolute" }
    $item = Get-Item -LiteralPath $absolute -Force
    if ($item.PSIsContainer -or $item.Length -ne $entry.bytes -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "File changed or linked: $absolute" }
    $parent = $item.Directory
    while ($parent -and $parent.FullName.StartsWith($projectRoot, [StringComparison]::OrdinalIgnoreCase)) {
        if (-not $checkedDirectories.Add($parent.FullName)) { break }
        if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked parent: $($parent.FullName)" }
        $parent = $parent.Parent
    }
    $validated++
    if ($validated % 10000 -eq 0) { Write-Output "Validated $validated / $($manifest.count) files" }
}
Write-Output "All $validated targets validated within explicit project directories. Starting deletion."
$freeBefore = (Get-PSDrive C).Free
$deletedBytes = [long]0
$deletedCount = 0
$journal = [IO.StreamWriter]::new((Join-Path $reportRoot 'deleted_files.jsonl'), $false, [Text.UTF8Encoding]::new($false))
try {
    foreach ($entry in $manifest.files) {
        # File-only deletion: no recursive deletion and no shell handoff.
        Remove-Item -LiteralPath $entry.path -Force -ErrorAction Stop
        $deletedBytes += [long]$entry.bytes
        $deletedCount++
        $journal.WriteLine(($entry | ConvertTo-Json -Compress))
        if ($deletedCount % 5000 -eq 0) {
            $journal.Flush()
            Write-Output "Deleted $deletedCount / $($manifest.count) files; $([math]::Round($deletedBytes/1GB,2)) GiB"
        }
    }
} finally {
    $journal.Dispose()
    [ordered]@{date=(Get-Date -Format o);planned_files=$manifest.count;deleted_files=$deletedCount;deleted_bytes=$deletedBytes;complete=($deletedCount -eq $manifest.count);free_before=$freeBefore;free_after=(Get-PSDrive C).Free;manifest_sha256=(Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $reportRoot 'execution.json') -Encoding utf8
}
Get-Content -LiteralPath (Join-Path $reportRoot 'execution.json')
