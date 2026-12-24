# GeoBench 0.2 · 23.12.2026

Первый версионный выпуск из Petrophysics-100. Сохранены ID, научные поля и пороги. Core — 78 записей, Extended — 96. Предлагаемые изменения условий и сложности не применялись. Результаты старых экспериментов, исходная выборка, адаптер и ключи не изменялись.

До изменений прошли 87 тестов. После изменений прошли 111 тестов, включая 24 новые проверки. В том числе повторный расчёт всех 100 ответов, совместимость пилота, состав выпусков, проверки структуры и контроль целостности, метрики и три прохода с подменой клиента. Сетевые вызовы моделей не выполнялись.

## Изменены

- README.md
- main.py
- datasets/loader.py
- evaluation/numerical.py
- evaluation/statistics.py

## Созданы

- datasets/releases.py
- datasets/schema.py
- evaluation/diagnostics.py
- tests/test_v02.py
- datasets/geophysics_core_v0.2.jsonl
- datasets/geophysics_extended_v0.2.jsonl
- datasets/geophysics_core_v0.2.manifest.json
- datasets/geophysics_extended_v0.2.manifest.json
- DATASET_AUDIT.md
- DATASET_AUDIT.csv
- DATASET_ISSUES.md
- PROJECT_AUDIT.md
- EXPERIMENT_PROTOCOL.md
- DATASET_ROADMAP.md
- SCHEMA.md
- CHANGELOG_v0.2.md

## Следующие изменения

Для изменения эталона нужен новый файл с новым номером версии, причиной и списком затронутых ID. Не заменять манифест или байты JSONL прежнего выпуска. Для следующей версии обновить перечень поддерживаемых релизов, проверки и протокол.

