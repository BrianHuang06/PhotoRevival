$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$drawingReferences = @([System.Drawing.Bitmap].Assembly.Location, [System.Drawing.Rectangle].Assembly.Location) + @((Get-ChildItem -LiteralPath $PSHOME -Filter 'System.Private.Windows*.dll').FullName)
Add-Type -ReferencedAssemblies $drawingReferences -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
public static class OracleMaskGeometry {
    public static double[] Measure(string path) {
        using (var input = new Bitmap(path))
        using (var bitmap = new Bitmap(input.Width, input.Height, PixelFormat.Format32bppArgb)) {
            using (var graphics = Graphics.FromImage(bitmap)) { graphics.DrawImageUnscaled(input, 0, 0); }
            int w = bitmap.Width, h = bitmap.Height, pitch = w + 1;
            var bits = bitmap.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
            var integral = new int[(w+1)*(h+1)];
            var row = new byte[w*4];
            int support = 0;
            try {
                for (int y=0; y<h; y++) {
                    Marshal.Copy(IntPtr.Add(bits.Scan0, y*bits.Stride), row, 0, row.Length);
                    int running=0;
                    for (int x=0; x<w; x++) {
                        int value = row[x*4] > 0 ? 1 : 0;
                        support += value; running += value;
                        integral[(y+1)*pitch+x+1] = integral[y*pitch+x+1] + running;
                    }
                }
            } finally { bitmap.UnlockBits(bits); }
            int radius = (int)Math.Ceiling(4.0*Math.Max(w,h)/512.0), expanded=0;
            for (int y=0; y<h; y++) {
                int top=Math.Max(0,y-radius), bottom=Math.Min(h,y+radius+1);
                for (int x=0; x<w; x++) {
                    int left=Math.Max(0,x-radius), right=Math.Min(w,x+radius+1);
                    int sum = integral[bottom*pitch+right]-integral[top*pitch+right]-integral[bottom*pitch+left]+integral[top*pitch+left];
                    if (sum>0) expanded++;
                }
            }
            return new double[] { w, h, radius, support/(double)(w*h), expanded/(double)(w*h) };
        }
    }
}
'@
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$outputRoot = Join-Path $projectRoot 'artifacts/evaluations/combined_oracle_repair_20260920'
$protocol = Get-Content -LiteralPath (Join-Path $outputRoot 'protocol.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$geometry = @{}
foreach ($item in $protocol.geometry_audit) { $geometry[$item.record_id] = $item }
$measurements = foreach ($sample in $protocol.samples) {
    $path = Join-Path $projectRoot $sample.mask_path
    $values = [OracleMaskGeometry]::Measure($path)
    if ([Math]::Abs($values[3] - $geometry[$sample.record_id].mask_fraction) -gt 1e-12) { throw ('Mask geometry mismatch: ' + $sample.record_id) }
    [PSCustomObject]@{
        record_id=$sample.record_id; dataset=$sample.source_dataset; level=$sample.level
        width=$values[0]; height=$values[1]; dilation_radius=$values[2]
        original_support_fraction=$values[3]; expanded_generation_fraction_at_source_resolution=$values[4]
        mask_sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
$result = [PSCustomObject]@{
    scope='All 213 existing validation pairs; read-only native-resolution geometry. Expansion matches square MaxFilter, before crop/resizing/padding. Not a new experiment or a change to inference.'
    protocol_sha256=(Get-FileHash -LiteralPath (Join-Path $outputRoot 'protocol.json') -Algorithm SHA256).Hash.ToLowerInvariant()
    script_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    measurements=$measurements
}
$result | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $outputRoot 'generation_mask_geometry.json') -Encoding UTF8
$measurements | Group-Object dataset | ForEach-Object {
    [PSCustomObject]@{dataset=$_.Name; pairs=$_.Count; mean_original=($_.Group.original_support_fraction | Measure-Object -Average).Average; mean_expanded=($_.Group.expanded_generation_fraction_at_source_resolution | Measure-Object -Average).Average}
} | Format-List
