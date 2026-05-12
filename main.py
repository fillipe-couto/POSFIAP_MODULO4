from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
import os
import librosa
import torch
import numpy as np
import sys
import termios
import tty

model_id = "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"
model = AutoModelForAudioClassification.from_pretrained(model_id)

feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, do_normalize=True)
id2label = model.config.id2label

def preprocess_audio(audio_path, feature_extractor, max_duration=30.0):
    audio_array, sampling_rate = librosa.load(audio_path, sr=None)
    
    max_length = int(feature_extractor.sampling_rate * max_duration)
    if len(audio_array) > max_length:
        audio_array = audio_array[:max_length]
    else:
        audio_array = np.pad(audio_array, (0, max_length - len(audio_array)))

    inputs = feature_extractor(
        audio_array,
        sampling_rate=feature_extractor.sampling_rate,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    return inputs

def predict_emotion(audio_path, model, feature_extractor, id2label, max_duration=30.0):
    inputs = preprocess_audio(audio_path, feature_extractor, max_duration)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_id = torch.argmax(logits, dim=-1).item()
    predicted_label = id2label[predicted_id]
    
    return predicted_label

def read_single_key(prompt):
    sys.stdout.write(prompt)
    sys.stdout.flush()
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return ch

def get_sample_options(samples_dir="samples", max_options=10):
    files = sorted(
        f for f in os.listdir(samples_dir)
        if os.path.isfile(os.path.join(samples_dir, f))
    )
    return {
        str(index): os.path.join(samples_dir, filename)
        for index, filename in enumerate(files[:max_options])
    }

def build_menu(samples):
    menu_lines = ["\nEscolha um áudio:"]
    for key, path in samples.items():
        menu_lines.append(f"  {key} - {os.path.basename(path)}")
    menu_lines.append("  q - sair")
    menu_lines.append("Digite o número do áudio ou 'q' para encerrar: ")
    return "\n".join(menu_lines)

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")

if __name__ == "__main__":
    samples = get_sample_options("samples", 10)
    if not samples:
        print("Nenhum arquivo encontrado na pasta samples.")
        sys.exit(1)

    clear_screen()
    while True:
        escolha = read_single_key(build_menu(samples)).strip().lower()
        if escolha == "q":
            print("Saindo...")
            break

        if escolha in samples:
            clear_screen()
            audio_path = samples[escolha]
            print(f"Processando {os.path.basename(audio_path)}...\n")
            predicted_emotion = predict_emotion(audio_path, model, feature_extractor, id2label)
            print(f"Áudio: {audio_path} -> Emoção prevista: {predicted_emotion}")
        else:
            print("Opção inválida. Pressione uma tecla de 0 a 9 ou 'q' para sair.")