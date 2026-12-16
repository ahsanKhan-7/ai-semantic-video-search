# AI Semantic Video Search Engine

This project allows users to upload a video and search inside it using natural language.
The app returns relevant timestamps and plays the matching video segment.

## Architecture

```mermaid
flowchart TD
    subgraph Index["1. Index the video, once"]
        V(["Upload video"]) --> A["Extract audio<br/>FFmpeg"]
        A --> W["Transcribe with timestamps<br/>faster-whisper"]
        W --> C["Group into 30 second chunks"]
        C --> E["Embed chunks<br/>all-MiniLM-L6-v2"]
    end
    subgraph Search["2. Search it, any number of times"]
        Q(["Natural language query"]) --> QE["Embed query"]
        QE --> S["Cosine similarity"]
        S --> K["Add keyword bonus"]
        K --> T["Top 3 matches"]
        T --> R["Refine start time<br/>from original segments"]
        R --> P(["Play the matching clip"])
    end
    E --> S
```

## Features

- Upload a video
- Extract audio using FFmpeg
- Transcribe speech using faster-whisper
- Create timestamped transcript chunks
- Generate embeddings using Sentence Transformers
- Search using cosine similarity
- Improve results using semantic score plus keyword bonus
- Refine playback timestamp using original transcript segments
- Play a relevant preview clip

## Tech Stack

- Python
- Streamlit
- faster-whisper
- Sentence Transformers
- NumPy
- imageio-ffmpeg

## How to Run Locally

Step 1:

pip install -r requirements.txt

Step 2:

streamlit run app.py

## Recommended Video Size

For free deployment, short videos are recommended.

Best: 3 to 10 minutes

Avoid: very large videos on free hosting

## Project Type

No vector database.
No LLM API.
Uses speech-to-text, embeddings, and cosine similarity.