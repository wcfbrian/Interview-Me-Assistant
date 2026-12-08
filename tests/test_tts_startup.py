import os
from pathlib import Path
import subprocess


def test_tts_startup_prepares_reference_before_launching_service(tmp_path):
    source = tmp_path / "voice-source.wav"
    source.write_bytes(b"source audio")
    prepared = tmp_path / "voice-ready.wav"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sox_args_path = tmp_path / "sox-args"
    service_args_path = tmp_path / "service-args"

    sox = fake_bin / "sox"
    sox.write_text(
        '#!/bin/sh\n'
        'printf "%s\\n" "$@" > "$SOX_ARGS_PATH"\n'
        'cp "$1" "$8"\n',
        encoding="utf-8",
    )
    sox.chmod(0o755)
    service = fake_bin / "sgl-omni"
    service.write_text(
        '#!/bin/sh\n'
        'test -s "$PREPARED_AUDIO_PATH"\n'
        'printf "%s\\n" "$@" > "$SERVICE_ARGS_PATH"\n',
        encoding="utf-8",
    )
    service.chmod(0o755)

    script = Path(__file__).parents[1] / "prepare-tts-reference.sh"
    result = subprocess.run(
        [
            "sh",
            str(script),
            str(source),
            str(prepared),
            "sgl-omni",
            "serve",
            "--config",
            "qwen3-tts-omni.yaml",
            "--port",
            "8000",
        ],
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "SOX_ARGS_PATH": str(sox_args_path),
            "PREPARED_AUDIO_PATH": str(prepared),
            "SERVICE_ARGS_PATH": str(service_args_path),
        },
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert sox_args_path.read_text(encoding="utf-8").splitlines() == [
        str(source),
        "-r",
        "24000",
        "-c",
        "1",
        "-b",
        "16",
        str(prepared),
    ]
    assert prepared.read_bytes() == b"source audio"
    assert service_args_path.read_text(encoding="utf-8").splitlines() == [
        "serve",
        "--config",
        "qwen3-tts-omni.yaml",
        "--port",
        "8000",
    ]
