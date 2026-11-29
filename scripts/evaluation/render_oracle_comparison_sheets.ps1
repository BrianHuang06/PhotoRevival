$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$outputRoot = Join-Path $projectRoot 'artifacts/evaluations/combined_oracle_repair_20260920'
$status = Get-Content -LiteralPath (Join-Path $outputRoot 'status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($status.completed_diffusion -ne 426) { throw 'Full inference must finish before rendering the final comparison sheets.' }
$protocol = Get-Content -LiteralPath (Join-Path $outputRoot 'protocol.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$examples = @(
    @{id='marked_texture_v3__clean_near_000063_heavy'; title='大数据集：固定首个来源的重度版本'; output='comparison_v3.png'},
    @{id='lrp_texture_v4__lrp_img111_heavy'; title='多纹理 v4：固定首个来源的重度版本'; output='comparison_v4.png'}
)
$background = [System.Drawing.Color]::FromArgb(246,244,239)
$brush = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::FromArgb(28,49,43))
$font = [System.Drawing.Font]::new('Microsoft YaHei',16,[System.Drawing.FontStyle]::Regular,[System.Drawing.GraphicsUnit]::Pixel)
$titleFont = [System.Drawing.Font]::new('Microsoft YaHei',23,[System.Drawing.FontStyle]::Bold,[System.Drawing.GraphicsUnit]::Pixel)
try {
    foreach ($example in $examples) {
        $sample = @($protocol.samples | Where-Object record_id -eq $example.id)
        if ($sample.Count -ne 1) { throw 'Expected one frozen sample' }
        $sample = $sample[0]
        $panels = @(@{label='配对原图（参考）'; path=(Join-Path $projectRoot $sample.clean_path); variant=$null})
        $methods = @(
            @{variant='input'; label='已有破损图'},
            @{variant='telea'; label='传统 Telea'},
            @{variant='base_hard'; label='基础 SDXL · 硬掩码写回'},
            @{variant='lora_hard'; label='当前 LoRA · 硬掩码写回'},
            @{variant='lora_oracle_alpha'; label='LoRA · 真值透明度写回（仅诊断）'}
        )
        foreach ($method in $methods) {
            $cell = Get-Content -LiteralPath (Join-Path $outputRoot ('cells/' + $example.id + '/' + $method.variant + '.json')) -Raw -Encoding UTF8 | ConvertFrom-Json
            $path = Join-Path $projectRoot $cell.output_path
            if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $cell.output_sha256) { throw 'Output hash mismatch' }
            $panels += @{label=$method.label; path=$path; variant=$method.variant; mse=$cell.scores.masked_mse}
        }
        $cellWidth=512; $imageHeight=512; $labelHeight=48; $heading=56; $footer=42
        $canvas = [System.Drawing.Bitmap]::new(3*$cellWidth,2*($imageHeight+$labelHeight)+$heading+$footer)
        $graphics = [System.Drawing.Graphics]::FromImage($canvas)
        try {
            $graphics.Clear($background)
            $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
            $graphics.DrawString($example.title,$titleFont,$brush,[single]14,[single]12)
            for ($index=0; $index -lt $panels.Count; $index++) {
                $panel=$panels[$index]
                $left=($index%3)*$cellWidth; $top=$heading+[Math]::Floor($index/3)*($imageHeight+$labelHeight)
                $graphics.DrawString($panel.label,$font,$brush,[single]($left+12),[single]($top+3))
                if ($null -ne $panel.variant) {
                    $graphics.DrawString(('破损区 MSE：{0:F2}（越低越好）' -f $panel.mse),$font,$brush,[single]($left+12),[single]($top+24))
                }
                $photo = [System.Drawing.Image]::FromFile($panel.path)
                try {
                    $scale=[Math]::Min(($cellWidth-16)/$photo.Width,($imageHeight-16)/$photo.Height)
                    $width=[int][Math]::Round($photo.Width*$scale); $height=[int][Math]::Round($photo.Height*$scale)
                    $rect=[System.Drawing.Rectangle]::new([int]($left+($cellWidth-$width)/2),[int]($top+$labelHeight+($imageHeight-$height)/2),$width,$height)
                    $graphics.DrawImage($photo,$rect)
                } finally { $photo.Dispose() }
            }
            $graphics.DrawString('共 213 对图片、71 个来源；完整页面保留全部结果。真实照片没有这里使用的真值透明度。',$font,$brush,[single]14,[single]($canvas.Height-29))
            $canvas.Save((Join-Path $outputRoot $example.output),[System.Drawing.Imaging.ImageFormat]::Png)
        } finally { $graphics.Dispose(); $canvas.Dispose() }
        Write-Output ('Saved ' + $example.output)
    }
} finally { $font.Dispose(); $titleFont.Dispose(); $brush.Dispose() }
