import unittest
from pathlib import Path


class TestDockerSttBakeContract(unittest.TestCase):
    def test_compose_bake_requires_faster_whisper_in_docker_requirements(self):
        repo = Path(__file__).resolve().parents[2]
        compose = (repo / "docker-compose.yml").read_text(encoding="utf-8")
        dockerfile = (repo / "brain" / "Dockerfile").read_text(encoding="utf-8")
        requirements = (repo / "brain" / "requirements.docker.txt").read_text(encoding="utf-8")

        self.assertIn("from faster_whisper import WhisperModel", dockerfile)
        self.assertRegex(compose, r"BAKE_STT:\s*\$\{BAKE_STT:-1\}")
        self.assertRegex(
            requirements,
            r"(?m)^faster-whisper(?:==[^\s]+)?\s*$",
            "Compose defaults BAKE_STT=1, so the Docker image must install faster-whisper.",
        )


if __name__ == "__main__":
    unittest.main()
