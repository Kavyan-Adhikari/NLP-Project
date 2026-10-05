import mlx_whisper
from pydub import AudioSegment
# also requires this package: audioop-lts

audio = AudioSegment.from_wav("harvard.wav")  # example audio

clip = audio[3000:5000]  # 3 to 5 seconds
clip.export("clip.wav", format="wav")

result = mlx_whisper.transcribe(
    "clip.wav",
    path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
    word_timestamps=True
)

print(result["text"])
