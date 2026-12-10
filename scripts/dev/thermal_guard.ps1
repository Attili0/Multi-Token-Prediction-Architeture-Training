<#
Thermal guard (Windows host, model-agnostic). Reads GDDR6X "Memory Temperature" of both GPUs from the NVIDIA Inspector
window (owner-drawn UI, so: PrintWindow capture -> Windows.Media.Ocr), cross-checks the core temperature with
nvidia-smi, and writes <data>\gemma4-12b\thermal\status.json every few seconds. Containers read it through
src/gemma4_mtp/thermal.py (fail-closed: missing/stale/unparsable data pauses the work).

Usage:  powershell -ExecutionPolicy Bypass -File scripts\dev\thermal_guard.ps1 [-IntervalS 5] [-Once]
Requirements: nvidiaInspector.exe window open in its two-column layout (left column = GPU 0, right = GPU 1), not minimized.
Mapping is validated each sample: the OCR'd GPU Temperature must be within 6 C of nvidia-smi for that GPU, else mem_c = null.
#>
param([int]$IntervalS = 5, [switch]$Once, [switch]$Dump, [string]$InspectorPath = "C:\nvidiaInspector\nvidiaInspector.exe",
      [string]$OutDir = "$env:USERPROFILE\gemma4-mtp-data\gemma4-12b\thermal")
Add-Type -AssemblyName System.Drawing, System.Runtime.WindowsRuntime
Add-Type @"
using System;using System.Runtime.InteropServices;
public class GW{[DllImport("user32.dll")]public static extern bool GetWindowRect(IntPtr h,out RECT r);
[DllImport("user32.dll")]public static extern bool PrintWindow(IntPtr h,IntPtr dc,uint f);
[DllImport("user32.dll")]public static extern bool IsIconic(IntPtr h);
[DllImport("user32.dll")]public static extern bool SetWindowPos(IntPtr h,IntPtr a,int x,int y,int cx,int cy,uint f);
[DllImport("user32.dll")]public static extern bool ShowWindow(IntPtr h,int c);
[DllImport("user32.dll")]public static extern bool EnumWindows(CB cb,IntPtr l);
[DllImport("user32.dll")]public static extern uint GetWindowThreadProcessId(IntPtr h,out uint pid);
[DllImport("user32.dll")]public static extern bool IsWindowVisible(IntPtr h);
public delegate bool CB(IntPtr h,IntPtr l);
public static System.Collections.Generic.List<IntPtr> Tall(uint[] pids,int minH){var l=new System.Collections.Generic.List<IntPtr>();EnumWindows((h,x)=>{uint p;GetWindowThreadProcessId(h,out p);RECT r;if(Array.IndexOf(pids,p)>=0&&IsWindowVisible(h)&&GetWindowRect(h,out r)&&(r.B-r.T)>=minH)l.Add(h);return true;},IntPtr.Zero);return l;}
[StructLayout(LayoutKind.Sequential)]public struct RECT{public int L,T,R,B;}}
"@
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.RandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(-1) | Out-Null; $task.Result }
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) { throw "Windows OCR engine unavailable" }
New-Item -ItemType Directory -Force $OutDir | Out-Null

function Get-InspectorWindow {
    # The sensor-monitor window (two columns, ~340x1200) is a separate top-level window of nvidiaInspector.exe.
    $pids = [uint32[]]@(Get-Process nvidiaInspector -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    if ($pids.Count -eq 0) { Start-Process $InspectorPath; Start-Sleep 5; return $null }
    $w = [GW]::Tall($pids, 600)
    if ($w.Count -gt 0) { return $w[0] }
    $null
}
function Parse-Temp([string]$raw) {
    # OCR sometimes drops the decimal point ("98.5" -> "985"): 4 digits or >=130 without a separator -> divide by 10.
    $raw = $raw -replace ',', '.'
    if ($raw -match '\.') { return [double]$raw }
    $v = [double]$raw
    if ($raw.Length -ge 4 -or $v -ge 130) { return $v / 10 }
    $v
}
function Read-Column([System.Drawing.Bitmap]$bmp, [int]$x0, [int]$w) {
    $rect = New-Object System.Drawing.Rectangle $x0, 0, $w, $bmp.Height
    $crop = $bmp.Clone($rect, $bmp.PixelFormat)
    $big = New-Object System.Drawing.Bitmap ($w * 2), ($bmp.Height * 2)
    $g = [System.Drawing.Graphics]::FromImage($big); $g.InterpolationMode = 'HighQualityBicubic'
    $g.DrawImage($crop, 0, 0, $big.Width, $big.Height); $g.Dispose()
    $ms = New-Object System.IO.MemoryStream; $big.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); $ms.Position = 0
    $ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $sb = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($engine.RecognizeAsync($sb)) ([Windows.Media.Ocr.OcrResult])
    $crop.Dispose(); $big.Dispose(); $ms.Dispose()
    $t = @{}
    foreach ($line in $res.Lines) {
        $s = $line.Text
        if ($Dump) { Write-Host "  OCR[$x0]: $s" }
        if ($s -match 'Memory\s*Temp\w*\s*:?\s*(\d{2,4}(?:[.,]\d)?)') { $t.mem = (Parse-Temp $Matches[1]) }
        elseif ($s -match 'Hot\s*Spot\s*:?\s*(\d{2,4}(?:[.,]\d)?)') { $t.hot = (Parse-Temp $Matches[1]) }
        elseif ($s -match 'GPU\s*Temp\w*\s*:?\s*(\d{2,4}(?:[.,]\d)?)') { $t.core = (Parse-Temp $Matches[1]) }
    }
    $t
}
function Sample {
    $smi = @{}
    foreach ($l in (nvidia-smi --query-gpu=index,temperature.gpu --format=csv,noheader,nounits)) { $a = $l -split ',\s*'; $smi[[int]$a[0]] = [double]$a[1] }
    $gpus = @{}; foreach ($i in $smi.Keys) { $gpus["$i"] = @{ mem_c = $null; core_c = $smi[$i]; hotspot_c = $null; src = "nvidia-smi core only" } }
    $h = Get-InspectorWindow
    if (-not $h) { Write-Warning "NVIDIA Inspector sensor window not found (open its monitoring window: two columns of graphs)"; return $gpus }
    if ([GW]::IsIconic($h)) { [GW]::ShowWindow($h, 4) | Out-Null; Start-Sleep -Milliseconds 700 }
    $r = New-Object GW+RECT; [GW]::GetWindowRect($h, [ref]$r) | Out-Null
    $w = $r.R - $r.L; $ht = $r.B - $r.T
    if ($w -lt 200 -or $ht -lt 200) { return $gpus }
    # PrintWindow returns a blank frame for this owner-drawn window, so capture the screen region instead and keep the
    # window topmost (without stealing focus) so nothing covers it.
    [GW]::SetWindowPos($h, [IntPtr](-1), 0, 0, 0, 0, 0x0001 -bor 0x0002 -bor 0x0010) | Out-Null
    Start-Sleep -Milliseconds 150
    $bmp = New-Object System.Drawing.Bitmap $w, $ht
    $gr = [System.Drawing.Graphics]::FromImage($bmp); $gr.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size); $gr.Dispose()
    if ($Dump) { $bmp.Save("$OutDir\last_capture.png") }
    $half = [int]($w / 2)
    $cols = @{ "0" = (Read-Column $bmp 0 $half); "1" = (Read-Column $bmp $half ($w - $half)) }
    $bmp.Dispose()
    foreach ($k in $cols.Keys) {
        $c = $cols[$k]
        # accept only if the OCR'd core temp agrees with nvidia-smi (validates column->GPU mapping and OCR) and memory is plausible
        if ($c.mem -and $c.core -and [math]::Abs($c.core - $smi[[int]$k]) -le 6 -and $c.mem -ge 15 -and $c.mem -le 130) {
            $gpus[$k].mem_c = $c.mem; $gpus[$k].hotspot_c = $c.hot; $gpus[$k].src = "nvidiaInspector OCR"
        }
    }
    $gpus
}
$lastGood = @{}  # k -> @{mem; hot; at}; a failed OCR frame reuses the last good value for up to 30 s instead of flapping to 'unknown'
do {
    $t0 = Get-Date
    try { $g = Sample } catch { $g = @{}; Write-Warning $_.Exception.Message }
    foreach ($k in @($g.Keys)) {
        if ($null -ne $g[$k].mem_c) { $lastGood[$k] = @{ mem = $g[$k].mem_c; hot = $g[$k].hotspot_c; at = Get-Date } }
        elseif ($lastGood.ContainsKey($k) -and ((Get-Date) - $lastGood[$k].at).TotalSeconds -le 30) { $g[$k].mem_c = $lastGood[$k].mem; $g[$k].hotspot_c = $lastGood[$k].hot; $g[$k].src = "held last good (OCR miss)" }
    }
    $obj = @{ ts = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); gpus = $g }
    $json = $obj | ConvertTo-Json -Depth 5
    $tmp = Join-Path $OutDir "status.json.tmp"; [IO.File]::WriteAllText($tmp, $json)
    Move-Item -Force $tmp (Join-Path $OutDir "status.json")
    Write-Host ("{0:HH:mm:ss} " -f (Get-Date)) -NoNewline
    foreach ($k in ($g.Keys | Sort-Object)) { Write-Host ("GPU{0} mem={1} core={2} | " -f $k, $g[$k].mem_c, $g[$k].core_c) -NoNewline }
    Write-Host ""
    if (-not $Once) { Start-Sleep -Seconds ([math]::Max(1, $IntervalS - ((Get-Date) - $t0).TotalSeconds)) }
} while (-not $Once)
