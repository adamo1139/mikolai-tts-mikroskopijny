---
license: openmdw-1.1
language:
- pl
pipeline_tag: text-to-speech
tags:
- polish
- mikroskopijny
- pytorch
- audio
---

# MikołAI Mikroskopijny 0.1

Polski syntezator mowy z jednym głosem męskim o nazwie **Poziomka**. Ma **98 966 parametrów**. Przyjmuje zwykły tekst po polsku i generuje dźwięk mono w 24 kHz. Działa na CPU bez zewnętrznego wokodera i bez eSpeak.

Plik [model.safetensors](model.safetensors) zajmuje {{size}} KiB. To rozmiar samych wag FP32 z nagłówkiem. Uruchomienie przykładu wymaga również Pythona i biblioteki PyTorch.

## Posłuchaj

Poniższe próbki powstały z opublikowanych wag przy domyślnym tempie i ziarnie 42. Te same zdania można porównać z [MikołAI Tyci Tyci 0.3](https://huggingface.co/cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS#odsłuch).

| Tekst | Odsłuch |
|---|---|
| Dzień Dobry, umawiała się Pani na strzyżenie włosów u nas na jutro, czy Pani wizyta jest aktualna? | <audio controls preload="none" src="https://huggingface.co/{{repo}}/resolve/main/probki/wizyta.wav"></audio> |
| Barton szukał swojego nazwiska w oddziałach zmechanizowanych i zwiadowczych ale bez skutku. | <audio controls preload="none" src="https://huggingface.co/{{repo}}/resolve/main/probki/zdanie_1.wav"></audio> |
| Prezydent przemawiał do narodu że całe zamieszanie zostanie wyjaśnione jeszcze do końca tego roku. | <audio controls preload="none" src="https://huggingface.co/{{repo}}/resolve/main/probki/zdanie_2.wav"></audio> |
| Byłem ze znajomymi na boisku, podzieliliśmy się wcześniej na kilka drużyn i graliśmy mecze w piłkę nożną. | <audio controls preload="none" src="https://huggingface.co/{{repo}}/resolve/main/probki/zdanie_3.wav"></audio> |
| Jednak po chwili wszystko wróciło do normy, sklep się odbudował, my za to odstawiliśmy wózki i chodzimy ze szklanym pucharkiem do lodów. | <audio controls preload="none" src="https://huggingface.co/{{repo}}/resolve/main/probki/zdanie_4.wav"></audio> |
| Spacerowałam sobie po lesie z Eevee gdzie zauważyłam jakiegoś przechodzącego się pokemona sprawdziłam w pokedexie co to za pokemon. | <audio controls preload="none" src="https://huggingface.co/{{repo}}/resolve/main/probki/zdanie_5.wav"></audio> |

## Pierwsze nagranie na CPU

Użyj Pythona 3.11 lub nowszego i zainstaluj [kod syntezy](https://github.com/adamo1139/mikolai-tts-mikroskopijny/tree/{{revision}}).

```bash
python -m pip install "mikolai-tts-mikroskopijny[hf] @ git+https://github.com/adamo1139/mikolai-tts-mikroskopijny.git@{{revision}}"
python -m mikroskopijny.infer \
  --repo {{repo}} \
  --text "Dzień dobry! Jak się masz?" --output poziomka.wav
```

Przy pierwszym uruchomieniu program pobierze `config.json` i `model.safetensors`. Możesz też zapisać oba pliki w jednym katalogu i użyć `--model ./katalog` zamiast `--repo`. Dłuższy tekst podaj przez `--text-file tekst.txt` w kodowaniu UTF-8. Opcja `--speed 1.1` przyspiesza mowę, a `--speed 0.9` ją spowalnia.

## Synteza w Pythonie

Wczytaj model raz i używaj go do kolejnych wypowiedzi. Funkcja `speak` zwraca jednowymiarową tablicę NumPy typu `float32`.

```python
import soundfile as sf
import torch
from mikroskopijny.infer import load_hf, speak

torch.set_num_threads(1)
model = load_hf("{{repo}}")
wav = speak(model, "Dzień dobry! Jak się masz?", speed=1.0, seed=42)
sf.write("poziomka.wav", wav, model.cfg.sr)
```

## Jak powstaje głos

Moduł wymowy z [MikołAI Tyci](https://github.com/adamo1139/mikolai-tts-tyci) rozwija zapis liczb i skrótów, wyznacza głoski oraz oznacza akcent. Sieć przewiduje czas trwania głosek, wysokość głosu, dźwięczność i obwiednie widmowe. Syntezator sumuje do 80 składowych harmonicznych i dodaje filtrowany szum. Architektura bazuje na [AuroraTTS-100K](https://huggingface.co/AuroraAI-Research/AuroraTTS-100K).

## Dane i trening

Model trenowano od zera na około 1500 godzinach polskiej mowy syntetycznej wygenerowanej przez VoxCPM2. Zbiór treningowy zawierał {{train}} wypowiedzi, a walidacyjny {{validation}}. Trening prowadzono na ośmiu kartach RTX 3090 Ti. Od kroku 90 000 generator uczył się również z udziałem trzech dyskryminatorów widmowych.

Wagi do syntezy powstały przez uśrednienie wag EMA generatora z kroków **{{steps}}**. Każdy checkpoint miał taki sam udział w średniej (WSM). Konfigurację i listę kroków zawiera [config.json](config.json).

## Ograniczenia

Model obsługuje jeden polski głos. Obce nazwy, skróty i nietypowe zapisy liczb mogą wymagać zapisu słownego. Długie wypowiedzi są dzielone na fragmenty, co może zmienić intonację i długość pauz. Przy zastosowaniach wymagających dokładnej wymowy warto odsłuchać wynik.

Wagi udostępniono na licencji [OpenMDW 1.1](LICENSE). [Kod treningu i syntezy](https://github.com/adamo1139/mikolai-tts-mikroskopijny/tree/{{revision}}) jest dostępny na licencji Apache 2.0.
