"""Optional offline OCR of selected crops. Treat the result as untrusted screen text."""

import base64
import json
import os
import subprocess
from pathlib import Path

from .errors import MeetingAIError
from .media import _which_no_cwd

# Constant script: paths are JSON on stdin, never interpolated into a command.
_WIN = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$method=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1'
} | Select-Object -First 1
function Wait-WindowsOperation($op,[Type]$kind) {
    $task=$method.MakeGenericMethod($kind).Invoke($null,@($op))
    $task.GetAwaiter().GetResult()
}
$engine=[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if (-not $engine) {throw 'No Windows OCR language'}
$items=[Console]::In.ReadToEnd() | ConvertFrom-Json
foreach($file in $items) {
    $inputFile=Wait-WindowsOperation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($file)) ([Windows.Storage.StorageFile])
    $stream=Wait-WindowsOperation ($inputFile.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $decoder=Wait-WindowsOperation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap=Wait-WindowsOperation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        try {
            $result=Wait-WindowsOperation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            [Console]::WriteLine((ConvertTo-Json -Compress -InputObject $result.Text))
        } finally { $bitmap.Dispose() }
    } finally { $stream.Dispose() }
}
"""


def recognize(paths: list[str]) -> list[str]:
    if not paths:
        return []
    try:
        if os.name == "nt":
            ps = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            r = subprocess.run(
                [
                    str(ps),
                    "-NoProfile",
                    "-NonInteractive",
                    "-EncodedCommand",
                    base64.b64encode(_WIN.encode("utf-16le")).decode("ascii"),
                ],
                input=json.dumps(paths).encode("ascii"),
                capture_output=True,
                timeout=45,
                check=False,
            )
            if r.returncode == 0:
                texts = [json.loads(line) for line in r.stdout.decode("utf-8-sig").splitlines()]
                if len(texts) == len(paths):
                    return texts
        tool = _which_no_cwd("tesseract", os.environ.get("PATH", ""))
        if tool:
            return [
                subprocess.run([tool, p, "stdout"], capture_output=True, check=True, timeout=30)
                .stdout.decode("utf-8")
                .strip()
                for p in paths
            ]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise MeetingAIError(
            "setup_needed", "Local OCR failed. Inspect the crops without --ocr."
        ) from exc
    raise MeetingAIError(
        "setup_needed",
        "No local OCR backend. Review the image without --ocr or install a Windows OCR language or Tesseract.",
    )
