# MikołAI Mikroskopijny

Polski syntezator mowy dla jednego głosu. Wersja 0.1 ma **98 966 parametrów**, a eksperymentalna 0.2 z filtrem FIR 129 ma **98 950**. Obie generują sygnał mono 24 kHz. Repozytorium zawiera kod treningu, walidacji, eksportu i syntezy na CPU. Dane i wytrenowane głosy trzeba dostarczyć oddzielnie.

Architektura bazuje na [AuroraTTS-100K](https://huggingface.co/AuroraAI-Research/AuroraTTS-100K). Polski moduł wymowy i format adnotacji pochodzą z [MikołAI Tyci](https://github.com/adamo1139/mikolai-tts-tyci). Trening korzysta bezpośrednio z wyrównanych nagrań. Ten wariant nie wymaga nauczyciela Piper i nie obsługuje wag sanoTTS.

## Instalacja i test na CPU

Wymagany jest Python 3.11 lub nowszy. Do treningu na GPU wybierz wersję PyTorch z obsługą CUDA.

```bash
git clone https://github.com/adamo1139/mikolai-tts-mikroskopijny.git
cd mikolai-tts-mikroskopijny
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[pack,hf]'
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

Testy tworzą tymczasowy zbiór syntetyczny. Sprawdzają gradienty, podział batchy między procesy, odczyt PCM z pakietu, trening z GAN, wznowienie oraz eksport do WAV. Krótki test sprawdza poprawność działania kodu. Jakość mowy i RTF na docelowym CPU wymagają osobnego pomiaru po treningu.

## Dane

Użyj dwóch rozłącznych manifestów JSONL przygotowanych przez Tyci dla jednego mówcy. Obok każdego manifestu musi być `annotations.json` z polami `complete` ustawionym na `true`, `fingerprint` i `acoustic_root`. Opcja `--acoustic-root` pozwala zmienić katalog cech po przeniesieniu danych.

- Każdy wiersz zawiera `id`, `speaker`, `frontend`, `acoustic`, `annotation`, `frames`, `tokens`, `stress`, `durations` i `path`. Suma długości tokenów musi być równa liczbie ramek. Jedna ramka odpowiada 256 próbkom.
- W wersji kompaktowej `path` prowadzi do macierzy NumPy o wymiarach `frames × 3` z logarytmem F0 względem 200 Hz, flagą dźwięczności i energią. Pole `audio_path` wskazuje nagranie. Można też użyć plików PyTorch zawierających `wave` i `prosody`.
- Opcjonalny `--pack` przyjmuje gotowy pakiet treningowy Tyci v1 z plikami `pack.json`, `index.bin` i `records.bin`. Walidacja zawsze czyta osobne pliki. Zachowaj nagrania i cechy walidacyjne.
- Przy pierwszym uruchomieniu proces 0 indeksuje manifesty w katalogu wyników. Odczyt pakietu sprawdza zgodność manifestu, sumę SHA-256 indeksu i CRC odczytywanych rekordów.

## Trening na ośmiu GPU

Przykładowa konfiguracja startowa dla istniejącego środowiska Tyci i jego katalogów danych. Na GPU odczyt pakietu wymaga CuPy oraz `opus_gpu` z funkcją `opus_gpu._cuda.decode_group`. Na CPU pakiet obsługuje PyAV z libopus. Żeby trenować bez pakietu, pomiń `--pack` i `--opus-batch-size`. Wtedy `--workers` określa liczbę procesów wczytujących dane na każdą kartę.

```bash
source ../trening/.venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NCCL_P2P_LEVEL=SYS
export NCCL_SHM_DISABLE=1
export NCCL_CUMEM_HOST_ENABLE=0
ann=../dane/tyci_full_annotations_v1
out=../modele/mikolai_mikroskopijny_v1

torchrun --standalone --nproc_per_node=8 --tee 3 --log-dir "${out}_logs" \
  -m mikroskopijny.train \
  --train "$ann/train.tyci100k.jsonl" \
  --validation "$ann/validation.tyci100k.jsonl" \
  --pack ../dane/tyci_full_pack_v1 --opus-batch-size 1024 \
  --output "$out" --device cuda --bf16 \
  --steps 150000 --max-batch 64 --batch-frames 40000 --crop 128 --seed 42 \
  --gpu-crops --fused-harmonics --fused-adamw \
  --learning-rate 0.001 --lr-schedule constant --ema 0.999 \
  --gan-start 90000 --critic-lr 0.0002 \
  --log-every 50 --save-every 1000 --keep-every 10000 \
  --sample-every 10000 --validation-batches 16 \
  --wandb mikolai --wandb-name "$(basename "$out")"
```

Na każdą kartę przypada do 64 wypowiedzi i do 40 000 ramek z dopełnieniem. Sampler grupuje podobne długości, losuje kolejność batchy i daje każdej karcie tyle samo wypowiedzi w danym kroku. Globalny batch wynosi maksymalnie 512 wypowiedzi. DDP synchronizuje gradienty co krok. BF16 obejmuje część neuronową generatora. Syntezator i obliczenia widmowe pracują w FP32.

Każdy proces zbiera całe batche do osiągnięcia 1024 nagrań (ostatnia grupa może być krótsza). W tle `opus_gpu` dekoduje skompresowane rekordy na karcie tego procesu. PCM16 zostaje na GPU. Kernel Tritona zmienia częstotliwość próbkowania z 48 na 24 kHz tylko dla wybranego wycinka, uwzględniając sąsiednie próbki na brzegach filtra. Rekordy zapisane jako PCM 24 kHz są obsługiwane osobno w tym samym batchu.

Trening na GPU domyślnie używa Tritona do syntezy harmonicznych i wycinania fragmentów Opus oraz scalonego optymalizatora AdamW. Opcje `--no-gpu-crops --no-fused-harmonics --no-fused-adamw` włączają implementacje referencyjne. W trybie CPU te optymalizacje są wyłączone. Testy kerneli można uruchomić na CPU z zainstalowanym Tritonem przez `TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v`.

Przy treningu na wielu GPU trener zawsze ustawia `NCCL_P2P_LEVEL=SYS` przed inicjalizacją NCCL, także przy wznowieniu. Pozwala to na P2P między węzłami NUMA. Ustawienia `NCCL_SHM_DISABLE=1` i `NCCL_CUMEM_HOST_ENABLE=0` w przykładzie służą do obejścia problemu z pamięcią współdzieloną na tej maszynie. Na innych maszynach można je pominąć.

Przy wznowieniu powtórz polecenie z dodatkowym argumentem `--resume "$out/last.pt"`. Zachowaj te same dane, tryb odczytu, liczbę procesów, batch na proces i seed. Opcja `--steps` określa docelowy numer kroku. Aby wrócić do starszego `step-*.pt`, wskaż go przez `--resume` i podaj nowy, pusty katalog wyników.

Aby zmienić limity batcha przy wznowieniu, dodaj jednorazowo `--reset-sampler`. Wagi, EMA, optymalizatory i numer kroku pozostają zachowane. Kolejność przykładów rozpoczyna się od nowej pierwszej epoki, więc część danych może się powtórzyć. Aby wznowić stary trening bez zmiany kolejności, użyj `--batch-size 6 --batch-frames 0`.

## Dotrenowanie wersji 0.2 z PulseMel

PulseMel zastępuje sumowanie osobnych harmonicznych ciągiem impulsów o ograniczonym paśmie. Impulsy i szum są filtrowane na wspólnej siatce STFT. Po jednej odwrotnej transformacji sygnał przechodzi przez uczony FIR. W samym syntezatorze każdy współczynnik FIR to jeden parametr.

Skrypt dla ośmiu GPU aktywuje środowisko Tyci i używa ścieżek do danych oraz checkpointu zdefiniowanych na początku pliku. Aby rozpocząć nowy eksperyment, uruchom

```bash
FIR_TAPS=129 bash scripts/finetune_hybrid.sh
```

Opcja `--init-hybrid` pobiera wagi EMA z pojedynczego checkpointu treningowego 0.1. Zachowuje numer kroku i pozycję samplera. Pomija 80 przesunięć fazowych i rozszerza wyuczony FIR 65 zerami po obu stronach. Do wyboru są długości 65, 129, 257 i 513. Nowe współczynniki zaczynają wpływać na dźwięk dopiero po aktualizacji wag.

Skrypt dotrenowuje cały generator od kroku 150 001 do 180 000 ze stałym LR 0,0002. Optymalizatory i dyskryminatory zaczynają od nowa. Po 3000 krokach włącza się GAN z LR dyskryminatorów 0,0001. Aby wznowić ten sam eksperyment, przekaż skryptowi katalog wypisany przy starcie jako jedyny argument. Trener odczyta długość filtra i stan optymalizatorów z `last.pt`.

Po zakończeniu treningu ustaw `out` na katalog tego eksperymentu. Poniższe polecenie przygotowuje lokalną paczkę z pojedynczą EMA, kartą modelu i próbkami do odsłuchu.

```bash
source ../trening/.venv/bin/activate
PYTHONPATH="$PWD/src" python -m mikroskopijny.release \
  --run "$out" --hybrid-step 180000 --output ../syntezy/mikroskopijny_180k
```

## Learning rate i W&B

Generator domyślnie używa stałego LR 0,001 od pierwszego kroku, również po wznowieniu. Dyskryminatory od chwili włączenia GAN mają stały LR 0,0002. Poprzedni harmonogram można wybrać przez `--lr-schedule cosine --warmup 2000 --min-lr 0.00002`.

Przykład na osiem GPU wymaga W&B. Jeśli brakuje pakietu, zainstaluj go przez `python -m pip install -e '.[wandb]'` i zaloguj się przez `wandb login`. Pomiń `--wandb` i `--wandb-name`, aby trenować bez tej integracji.

Tylko proces 0 loguje konfigurację, metryki z całej grupy, wyniki walidacji i wygenerowane próbki WAV do projektu podanego przez `--wandb`. Oś wykresów odpowiada krokom treningu. Wznowienie z `last.pt` w tym samym katalogu i projekcie używa ID z `wandb_run.json`. Nowy katalog tworzy osobny przebieg. Do lokalnych testów bez wysyłania danych ustaw `WANDB_MODE=offline`.

## Co mierzy trening

Model przewiduje czas trwania głosek, wysokość głosu, dźwięczność i obwiednie widmowe harmonicznych oraz szumu. Syntezator sumuje do 80 harmonicznych i dodaje filtrowany szum. W treningu i walidacji model korzysta z referencyjnych czasów trwania oraz wysokości głosu dla tokenów, a syntezator z referencyjnego F0 i dźwięczności. Odsłuch z tekstu korzysta wyłącznie z predykcji modelu.

- Funkcja straty obejmuje czas trwania, wysokość głosu, dźwięczność, STFT dla czterech rozmiarów okna i log-mel. Od kroku 90 000 dochodzą trzy dyskryminatory widmowe z LS-GAN i dopasowaniem cech. Ustaw `--gan-start 0`, aby wyłączyć GAN.
- `metrics.jsonl` i konsola pokazują średnie z okna. `audio_seconds_per_second` liczy pełne długości wypowiedzi na wszystkich kartach, a `crop_seconds_per_second` tylko fragmenty objęte stratą widmową. Przy 128 ramkach to maksymalnie 1,365 s na nagranie. Oba pomiary pomijają zapis i walidację.
- `data_wait_seconds` mierzy czas oczekiwania na gotowy batch na krok, uśredniony po procesach. `batch_per_gpu` to średnia liczba wypowiedzi na kartę i krok, a `gpu_crop_fraction` to udział wypowiedzi przetworzonych przez kernel zmiany częstotliwości. `cpu_seconds_per_1000_audio` sumuje czas CPU procesów treningowych na 1000 sekund nagrań.
- Opcja `--profile-steps 4` po dziesięciu krokach rozgrzewki zapisuje pliki `profile-step-*-rank-*.txt` z tabelami operatorów na każdym procesie. Pomiar spowalnia pierwsze okno raportowania.
- `last.pt` zawiera stan treningu, w tym optymalizatory i EMA. `inference.pt` zawiera wagi EMA oraz metadane. `sample-*.wav` pozwala śledzić jakość samodzielnej syntezy. Tekst próbki można zmienić przez `--prompt`.

## Synteza na CPU

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m mikroskopijny.infer \
  --model "$out/inference.pt" \
  --text "Wypad na plażę. Na plaży są same parawany, bez ludzi. Morze jest bardzo niespokojne i fale są ogromne." \
  --speed 1 --seed 42 --output odsluch.wav
```

Kod jest dostępny na licencji [Apache 2.0](LICENSE). Źródła i zakres adaptacji opisują [NOTICE](NOTICE) oraz [NOTICE.tyci](NOTICE.tyci).

## Wydanie głosu Poziomka

[Szablon karty modelu](hf/README.md) zawiera teksty sześciu próbek oraz przykłady syntezy w Pythonie i z terminala. Skrypt uzupełnia kartę danymi z treningu, rozmiarem zapisanych wag i identyfikatorem bieżącego commitu. Przygotuj wydanie z czystej kopii kodu, którą można pobrać z GitHuba.

Po zakończeniu treningu na rigga, w aktywnym środowisku z PyTorch i `safetensors`, uruchom z katalogu repozytorium

```bash
bash scripts/prepare_release.sh
```

Skrypt szuka jednego pliku `../modele/*mikroskopijny*/step-00150000.pt`. Możesz też wskazać katalog treningu i nowy katalog docelowy jako dwa argumenty. W przypadku braku ostatniego pliku numerowanego eksporter sprawdzi krok w `last.pt` we wskazanym katalogu. Kopiuje cztery checkpointy i liczy średnią arytmetyczną wag EMA generatora z kroków 120 000, 130 000, 140 000 i 150 000. Sumuje w FP64 i zapisuje wynik w FP32. Inny zestaw kroków można podać przez `python -m mikroskopijny.release --run "$out" --steps 130000 140000 150000 --output ../syntezy/mikroskopijny_3`.

Domyślnie wynik trafia do `../syntezy/mikroskopijny_150k`. Eksporter zostawia istniejące wydania bez zmian i niczego nie wysyła do sieci.

- `checkpoints/` zawiera prywatne kopie pełnych checkpointów.
- `porownanie/` zawiera próbki „Wypad na plażę” z ostatniego EMA i z WSM z tym samym ziarnem.
- Tylko `hf/` jest przeznaczony do wysłania na Hugging Face po odsłuchu. Zawiera wagi generatora, konfigurację, kartę, licencję i sześć plików WAV wygenerowanych z ponownie wczytanych wag.

Przykład syntezy lokalnej z gotowego wydania

```bash
python -m mikroskopijny.infer --model ../syntezy/mikroskopijny_150k/hf \
  --text "Dzień dobry! Jak się masz?" --output poziomka.wav
```

Do pobierania modeli przez `--repo` i `load_hf` zainstaluj dodatek `python -m pip install -e '.[hf]'`. Opcja `--revision` wskazuje wersję repozytorium modelu.
