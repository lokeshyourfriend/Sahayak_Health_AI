
#!/bin/bash
set -e

# Download Ollama model
ollama pull hermes3:8b

# Verify model
ollama list

echo "Hermes 3 8B deployment completed!"
