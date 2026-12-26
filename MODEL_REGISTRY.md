# Реестр моделей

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
