import subprocess

def test_main_help():
    """Test that the main script runs with --help."""
    result = subprocess.run(["python", "main.py", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "usage: main.py" in result.stdout
