# Реестр моделей

## Reader · вспомогательное распознавание русского текста

Два артефакта [ревизии PaddlePaddle](https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/tree/9a32171fc5718746875e1a261818884517975013) хранятся в `models/reader` вне репозитория. [Манифест с SHA-256](Config/reader-weights.json) и [правила загрузки](READER.md) фиксируют ONNX и таблицу символов. Apache-2.0 указана издателем для этого набора. ONNX Runtime использует CPU. Системное второе чтение через Windows.Media.Ocr требует доступного языка ru. Для офлайн-проверки выполните `./Restore-Context.ps1 -Reader -VerifyOnly`. Ничего не загружается во время обработки страниц.

## RTMW-x для проверки кистей · необязательный пакет

[Модель](https://huggingface.co/SceneWorks/dwpose-onnx/tree/c330a9609201343576b8b69d222e38c1486d2854) · [источник MMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) · [локальный манифест](Config/pose-weights.json).

Файл RTMW-x в ONNX с входом 384 × 288 хранится как `models/pose/rtmw-x.onnx`. Размер 229 320 930 байт. SHA-256 `bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054` совпал с `end2end.onnx` из архива OpenMMLab `rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip`, SHA-256 архива `a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd`. Для восстановления выбран отдельный файл с зафиксированной ревизией и текстом [Apache 2.0](https://huggingface.co/SceneWorks/dwpose-onnx/blob/c330a9609201343576b8b69d222e38c1486d2854/LICENSE). Условия исходных наборов данных отдельно не проверялись.

Локальный вывод через ONNX Runtime на CPU. Вместо постоянной загрузки проверяются наличие подходящей области и запас памяти. Веса и исходные страницы в репозиторий не входят. [Проверка и восстановление](MOSS.md).

## Геометрия реплик · Bubble Pop

| Поле | Значение |
|---|---|
| Источник | [letmutex/bubble-pop](https://github.com/letmutex/bubble-pop/tree/c3014907d73f762621a671e85acd4315f4493a95) · [веса ONNX](https://github.com/letmutex/bubble-pop/blob/c3014907d73f762621a671e85acd4315f4493a95/web-demo/assets/model.onnx) |
| Ревизия | `c3014907d73f762621a671e85acd4315f4493a95` |
| Модель | `models/lettering/balloon.onnx`, 3 752 020 байт, SHA-256 `96f55109b4bc5435565ced0e3a71f39442d31746e1e49c5f532d0328e8a4fe40` |
| Условия | [Apache 2.0](https://github.com/letmutex/bubble-pop/blob/c3014907d73f762621a671e85acd4315f4493a95/LICENSE), локальная копия в `models/lettering/LICENSE`. Лицензия модели не определяет права на мангу. |
| Исполнение | ONNX Runtime, CPU, до двух потоков внутри графа. Сеанс только на время оценки скана. Дополнительные веса в видеопамять не загружаются. |
| Область применения | Опциональный проход MOSS+ 1.6. Выделение облачков на исходном сером изображении. Не распознаёт текст или смысл реплик. |

Скан масштабируется с сохранением пропорций, свободное место дополняется белым. Вход NHWC 1 × 1024 × 768 × 1. Для нормализации используются 0,449 и 0,226. Карта содержит округлённые оценки каналов 0 и 2. Обработка описана в [press_bubbles.py](engine/mip/press_bubbles.py) и основана на [публичном примере](https://github.com/letmutex/bubble-pop/blob/c3014907d73f762621a671e85acd4315f4493a95/inference.py). Для восстановления есть отдельная команда в [MOSS.md](MOSS.md).

## Отдельная проба MOSS MangaColorist v1

Опциональная установка через `.\Restore-Context.ps1 -MossProbe`. Отдельная проверка — `.\Restore-Context.ps1 -MossProbe -VerifyOnly`. Манифест `Config/moss-probe.json` фиксирует три файла суммарным объёмом 20 061 499 292 байта. Нужна также локальная среда Studio с поддержкой MOSS Image в ComfyUI и основной VAE FLUX.2. В штатный проход пакет не загружается.

`tools/probe_moss.py` использует MOSS Image Base BF16, Qwen3.5 9B INT8 ConvRot, 252 слоя LoRA с весом 1, prompt comic с окончанием sure, исходный скан как латентный образец, ER-SDE, simple, shift 5 по умолчанию в этой сборке Comfy, CFG 3, 30 шагов, seed 7. В отрицательной ветви пропускается слой 22. Модель и текстовый энкодер выгружаются последовательно. Входы — обычные вертикальные страницы. Скрипт проверяет контрольные суммы и пишет в новый подкаталог `Logs`. Он не публикует результат в Result.

Пример после восстановления среды Studio и весов, если указанные файлы есть локально

```powershell
& .\engine\studio_runtime\py\python.exe -X utf8 tools/probe_moss.py Logs/moss-trial "input/Full manga/i_042.jpg"
```

Отдельная утилита `tools/context_light.py` принимает разрешённый локальный результат как источник мягкого освещения. Передайте путь к run.json, PNG Context, числовой карте материалов, исходному результату MOSS и новому выходному PNG. JSON рядом с ним хранит хеши, степень влияния и причины отказов. Перед запуском доступны параметры `--help`.

## Context 2.1 · опциональный комплект

Реестр `Config/context-weights.json` содержит имя, длину, SHA-256 и HTTPS-адрес с точным коммитом для каждого файла. `Restore-Context.ps1` не заменяет файл с другой суммой. Во время раскраски нет загрузчика из интернета. Хеши сверяются при первом использовании в текущем контексте. Общий объём комплекта 26 754 951 410 байт.

| Ключи | Назначение | Параметры |
|---|---|---|
| q4, te, mm, vae | Qwen Image Edit 2511 Q4_K_M, Qwen2.5-VL-7B Q4_K_M, визуальный проектор F16, VAE | sd-cli, Euler simple, flow shift 3, 4 шага, CFG 1, mmap, лимит размещения основной модели 10,5 ГБ |
| pp, 4s | PanelPainter v3 и Lightning 2511 V1.0 | оба адаптера 1,0, применение forward |
| ltext, lvision | Xenova CLIP ViT-L/14 | ONNX CPU, два вида по 224 × 224, 9 фраз, три группы |
| sa0–sa6 | Sana Manga Coloring INT8 | ONNX CPU, без тегов, 20 шагов, короткая сторона 512, без кэша пропуска шагов |

Повторно используются FLUX.2 klein Q8, автоматический сегментатор и Qwen3-VL из базовой сборки. Новых пакетов Python не требуется. Порядок исполнения и ограничения приведены в [архитектуре](ARCHITECTURE.md). Конфигурация стоит отдельно от `artifacts.json`, чтобы установка старых режимов не требовала нового комплекта.

## Colorization Engine 2.0 · фактические профили

В `Config/platform.json` уже зарегистрированы `color.draft` и `color.fast`. Для этого этапа новых внешних весов, адаптеров и пакетов нет. Профиль выбирается в `paint.backend`. Режимы Precise и Artistic используют одинаковые интерфейсы. Версии ниже сокращены до первых 12 знаков проверенных SHA‑256. Полные контрольные суммы находятся в `artifacts.json`.

| Профиль | Исполнение | Компоненты |
|---|---|---|
| `flux` | stable-diffusion.cpp, CUDA, Euler, 4 шага, CFG 1, seed из настроек | FLUX.2 klein 4B Q8_0 `24a812e8f9b6`, Qwen3 4B Q8_0 `8c2f07f26af9`, VAE `868fe7b343cc` |
| `color-unet` | ONNX Runtime CPU в CE2, старый Fast сохраняет DirectML | `color.onnx` `6635a423146e`, два масштаба серого изображения, без текстового условия |
| Интерпретация | ONNX Runtime, DirectML и CPU | `panels.onnx` `e66667bc6d5f`, `manga.onnx` `e8665cb3468a`, `skin.onnx` `069458f6b84e`, SAM 2.1 tiny encoder `667384d1e686`, decoder `c40f5aa7d37b` |
| Сцена и распознавание | llama.cpp и ONNX Runtime | Qwen3-VL-4B-Instruct Q5_K_M `29b491c682da`, mmproj `1b9f4e92f0fb`, CCIP `4ea118d16496` и `7e4646fdfbe3` |

Уточнение отдельного кадра ColorUNet после FLUX работает на CPU. В контрольном прогоне параметр `--max-vram 4.5` передавался только процессу sd-cli тестовой обёрткой. Он не задаёт потолок потребления всех процессов GPU. Рабочие настройки драйвера и ОС не менялись.

## Character Studio 4 · мимика

В [studio-weights.json](studio-weights.json) закреплены ревизии и контрольные суммы двух файлов для анализа. Они используются вместе с [Anima](https://huggingface.co/circlestone-labs/Anima) и [SnapRef v3](https://huggingface.co/0ppxnhximxr/snapref-v3). Веса не требуются основному Start.

| Компонент | Файл | Назначение |
|---|---|---|
| [HRNet v2](https://huggingface.co/hysts/anime-face-detector-hrnetv2) | `analysis/landmarks.safetensors` · 38 917 560 байт | 28 ориентиров по рамке исходного лица, CPU |
| [AnimeFace Unified PE-Core S16](https://huggingface.co/xiyihan/AnimeFace-Unified-PE-Core-S16) | `analysis/animeface.onnx` · 99 675 445 байт | Сопоставление признаков и теги для отбора, ONNX Runtime CPU |

`Restore-Studio.ps1` ставит `anime-face-detector==0.1.0` по [хешу](studio-face.txt) в изолированный каталог `studio_runtime/face`. Отдельный процесс использует совместимую сборку OpenCV из основного Python. Загрузчик LoRA проверяет количество наложенных слоёв и полный набор пар весов для экспорта с префиксом `diffusion_model.`. Поддержка этого формата не означает совместимость произвольных весов SDXL с Anima.

[study-research.json](study-research.json) хранит URL на фиксированные ревизии, размер, SHA-256 и объявленную лицензию девяти файлов данных и двенадцати экспериментальных адаптеров. Восстановление рабочей Studio их не скачивает. В исследовании также использовались Anima Preview, Anima Aesthetic 1.1 и [Illustrious XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0). Для последней SHA-256 равен `3e15ba00387db678ab4a099f75771c4f5ac67fda9e7100a01d263eaf30145aa9`. Ограничения базовых моделей и адаптеров сохраняются. См. [условия Anima](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md).

## Дополнительное окружение Character Studio

[studio-weights.json](studio-weights.json) содержит семь проверенных файлов с точными ревизиями, размером и SHA-256. Anima v1.0, Qwen3 0.6B, Qwen Image VAE, SnapRef v2a и v3, Anima Ref Adapter v2 и дополнительный [Neromashin Style LoHa от jk348](https://huggingface.co/jk348/neromashin-style-loha). Общий объём 7 142 514 318 байт. Вместе с одним механизмом визуального референса можно включить один стиль и одну внешность. [Restore-Studio.ps1](Restore-Studio.ps1) закрепляет полные ревизии ComfyUI, SnapRef и Ref Adapter. [studio-requirements.txt](studio-requirements.txt) фиксирует изолированное окружение PyTorch 2.12.1+cu130 и torchvision 0.27.1+cu130. Каталог `engine/studio_runtime/` локальный. Условия Anima допускают здесь личный некоммерческий эксперимент. Основной реестр и двигатели раскраски остаются прежними.

[artifacts.json](artifacts.json) фиксирует поставку, URL и SHA‑256 файлов. [Config/platform.json](Config/platform.json) связывает роли с моделями, исполнителями и устройствами. [TECHNOLOGY_RADAR.md](TECHNOLOGY_RADAR.md) хранит кандидатов, источники и ограничения. [EXPERIMENTS.md](EXPERIMENTS.md) хранит результаты сравнений.

При добавлении модели фиксировать модельную и лицензионную версию, источник, совместимость адаптеров, требования к памяти и проверенное устройство. Пропущенные сведения обозначать как неизвестные. Реестр платформы загружает ONNX через `Runtime`. Старый раскрасчик использует собственные вызовы. Хеш весов подтверждает целостность и даёт точку сравнения. Фактический исполнитель проверяется в журнале запуска.

Character Studio использует роль FLUX.2 klein 4B с несколькими входными изображениями через установленный stable-diffusion.cpp. Для оценки кандидатов используются manga.onnx, CCIP и RTMPose. Отдельных новых весов нет. Для каждого кандидата сохраняются SHA‑256 весов и CLI, хеши входных PNG, seed, разрешение, параметры сэмплирования и поле измеренной суммарной VRAM.
