import csv
import json
import hashlib
import shutil
from pathlib import Path
import pytest

import main
from datasets.loader import load_dataset
from evaluation.numerical import evaluate_numerical
from evaluation.statistics import calculate_statistics

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "datasets/geophysics_core_v0.2.jsonl"
EXT = ROOT / "datasets/geophysics_extended_v0.2.jsonl"


def test_release_and_audit():
    core = load_dataset(CORE)
    extended = load_dataset(EXT)
    with (ROOT / "DATASET_AUDIT.csv").open(encoding="utf-8-sig", newline="") as f:
        audit = {r["id"]: r for r in csv.DictReader(f)}
    assert len(core) == 78 and len(extended) == 96
    assert set(audit) == {f"petro100_ru_{n:03}" for n in range(1, 101)}
    assert [r for r in extended if r["domain"] == "CORE"] == core
    active = {r["id"] for r in extended}
    assert set(audit) - active == {f"petro100_ru_{n:03}" for n in range(16, 20)}
    for n in [8, 9, 10, 20, 25, 26, 27]:
        assert audit[f"petro100_ru_{n:03}"]["domain"] == "RELATED"
    for r in extended:
        a = audit[r["id"]]
        assert r["domain"] == a["domain"] and r["domain"] in {"CORE", "RELATED"}
        assert r["review_recommendation"] == a["recommendation"]
        assert r["competency_level"] == a["competency_level"]
        assert r["unit"] == a["unit"]
        assert evaluate_numerical(r, float(a["recalculated"]))["is_correct"]
    assert len(load_dataset(main.DATASET_PATH)) == 4


@pytest.mark.parametrize(
    "key,bad",
    [
        ("competency_level", "L6"),
        ("domain", "OUT_OF_SCOPE"),
        ("domain", "NEEDS_EXPERT_REVIEW"),
        ("subcategory", []),
        ("validation_status", "unknown"),
        ("source_page", True),
        ("source_page", 0),
        ("unit", "wrong"),
        ("quantity", "wrong"),
        ("source_quote", " "),
        ("metadata", None),
        ("review_recommendation", "EXCLUDE"),
        ("dataset_version", "0.1"),
        ("metadata.source_sha256", "xyz"),
        ("metadata.source_url", "file:///xyz"),
        ("metadata.source_page", 42),
        ("metadata.printed_page", False),
        ("metadata.chapter", 12),
        ("metadata.source_document", {}),
    ],
)
def test_schema(tmp_path, key, bad):
    row = load_dataset(CORE)[0]
    target = row["metadata"] if key.startswith("metadata.") else row
    target[key.split(".")[-1]] = bad
    path = tmp_path / "case.jsonl"
    path.write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_protect_release(tmp_path):
    p = tmp_path / CORE.name
    shutil.copyfile(CORE, p)
    with pytest.raises(ValueError, match="manifest"):
        load_dataset(p)
    shutil.copyfile(CORE.with_suffix(".manifest.json"), p.with_suffix(".manifest.json"))
    p.write_bytes(p.read_bytes().replace(b'"value": 0.18', b'"value": 0.17', 1))
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(p)


def test_multi_label_and_coverage():
    t = load_dataset(CORE)[0]
    good = evaluate_numerical(t, t["expected_answer"]["value"])
    bad = evaluate_numerical(t, 0)
    bad["error_categories"] = ["conceptual", "reasoning"]
    stats = calculate_statistics(
        [good, bad, evaluate_numerical(t, None)], [{"competency_level": "L2"}]
    )
    assert stats["api_success_rate"] == 75
    assert (
        stats["parse_success_rate"] == stats["mae_coverage"] == pytest.approx(200 / 3)
    )
    assert stats["mae_attempt_coverage"] == 50
    assert stats["accuracy_denominator"] == 3 and stats["accuracy"] == pytest.approx(
        100 / 3
    )
    assert stats["mae_count"] == 2 and stats["mae"] == pytest.approx(0.09)
    assert stats["by_competency_level"]["L2"]["api_failures"] == 1
    for label in ("api", "parsing", "conceptual", "reasoning"):
        assert stats["error_counts"][label] == 1
    bad["error_categories"] = ["made_up"]
    with pytest.raises(ValueError):
        calculate_statistics([bad])
    assert calculate_statistics([], [{}])["parse_success_rate"] is None


def test_repeats_without_network(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "configured_model", lambda name: "offline")
    calls = []

    def fake(*a, **kw):
        calls.append(kw)
        if len(calls) == 2:
            raise main.ClientError("offline")
        return "FINAL_ANSWER: 0.18", {"model": "local", "usage": {"total_tokens": 5}}

    monkeypatch.setattr(main, "ask_gigachat", fake)
    args = [
        "--dataset",
        str(CORE),
        "--results-dir",
        str(tmp_path),
        "--limit",
        "1",
        "--repeats",
        "3",
        "--live",
    ]
    with pytest.raises(SystemExit):
        main.main(args + ["--expect-sha256", "invalid"])
    assert not calls
    assert main.main(args) == 1 and len(calls) == 3
    result = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf8"))
    assert result["dataset"]["sha256"] == hashlib.sha256(CORE.read_bytes()).hexdigest()
    assert result["task_snapshot"] == load_dataset(CORE)[:1]
    assert result["statistics"]["accuracy"] == 100
    assert result["statistics"]["by_repeat"]["2"]["api_failures"] == 1
    assert result["api_errors"][0]["repeat"] == 2
    assert [r["repeat"] for r in result["results"]] == [1, 3]
    assert all(
        r["elapsed_s"] >= 0 and r["usage"]["total_tokens"] == 5
        for r in result["results"]
    )


def test_independent_calculations():
    from math import sqrt, degrees, acos, log, log2

    checks = [
        22.5 / 125,  # 001 Доля всех пор в полном объёме
        320 * (1 - 0.135),  # 002 Объём скелета по дополнению доли пор
        1 - 94.248 / (3.1416 * 2**2 * 10),  # 003 Диаметр преобразован в радиус цилиндра
        (108 - 0.12 * 600) / (0.27 - 0.12),  # 004 Объёмный баланс двух зон
        24 / 150,  # 005 Вододоступность как операционное определение пористости
        0.25 * 200 - 42 / 1,  # 006 Разность полного и вододоступного объёмов
        100
        * (
            1 - 18.9 / (1.05 * 100 * 0.22)
        ),  # 007 Доля недоступных пор относительно всех пор
        36 / 144,  # 008 Показатель механики грунтов с нормировкой на скелет
        0.6 / 1.6,  # 009 Пересчёт отношения пустот в пористость
        100 * (0.8 - 0.35) / 1.8,  # 010 Уплотнение при сохранении объёма зёрен
        (60 * 2.8 + 20) / 80,  # 011 Массовый баланс минерала и воды
        2.12 / 0.8,  # 012 Плотность скелета из сухой плотности
        (2.38 - 2.16) / 0.2,  # 013 Масса флюида по разности двух состояний
        (2.208 / 0.8 - 2.6)
        / (0.03 - 0.026),  # 014 Две стадии инверсии минерального состава
        0.3
        + 0.036
        / 0.24
        / (1.1 - 0.8),  # 015 Замещение флюида при неизменном поровом объёме
        0.28 - 0.19,  # 016 Гравитационное удержание в гидрогеологии
        (40 + 85) / 500,  # 017 Гравитационное дренирование образца
        750 * (0.23 - 0.07),  # 018 Водоотдача при осушении пласта
        100
        * (0.18 + 0.32 - 0.06 - 0.14)
        / (0.18 + 0.32),  # 019 Доля гравитационной отдачи двух образцов
        32.5 / 250,  # 020 Объёмная влажность после сушки
        0.03 * 20 / 5,  # 021 Фильтрация через колонку по градиенту напора
        48 / 300 / 8 * 12 / 6,  # 022 Коэффициент фильтрации по керновому опыту
        0.8 * 1.5**2,  # 023 Масштабирование расхода по сечению
        100 * 3 / 18,  # 024 Смещение оценки K из-за сопротивления фильтров
        0.6 / 0.24,  # 025 Переход к скорости воды в порах
        0.09 * 90 / 45,  # 026 Гидрогеологический трассер и перенос без задержки
        (20 * 0.12 + 30 * 0.28) / 0.06,  # 027 Суммирование времён переноса трассера
        42 / 28,  # 028 Геометрическая извилистость канала
        100 * (1 - 1.35 / 1.8),  # 029 Изменение пути при равной толщине
        sqrt(4 * 100),  # 030 Геометрическое среднее двух проницаемостей
        30**3 / (10 * 45),  # 031 Восстановление измерения из геометрического среднего
        (4 + 16) / 2,  # 032 Параллельные слои одинаковой мощности
        100 * 30 / (30 + 5 * 2),  # 033 Вклад слоя в расход через проводимость
        12 * (11 - 3) / (27 - 3),  # 034 Обратная задача о доле проводящего слоя
        9 / (3 / 2 + 6 / 12),  # 035 Гармоническое усреднение по толщине
        1 / (10 / 2 - 9 / 9),  # 036 Выделение сопротивления прослоя
        6 * (2 / 0.8) / (4 / 8 + 2 / 0.8),  # 037 Распределение напора между слоями
        2**3,  # 038 Кубическая чувствительность к раскрытию
        1.2**3 / 2,  # 039 Изменение раскрытия и частоты трещин
        (12 * 0.001 * 0.00008 / 1000 / 10 / 12) ** (1 / 3)
        * 1e6,  # 040 Обратный расчёт раскрытия в СИ
        27 / 75,  # 041 Определение водонасыщенности
        1 - 0.38 - 0.47,  # 042 Замыкание баланса трёх фаз
        1500 * 0.16 * 0.65,  # 043 Объём нефти в порах
        0.084 / 0.35,  # 044 Пористость через долю воды в породе
        (30 * 0.2 + 20 * 0.8) / 50,  # 045 Взвешивание насыщенности по поровому объёму
        100 * (0.7 - 0.25) / 0.75,  # 046 Нормировка вытеснения на начальный запас
        1000 * 10 * 0.35,  # 047 Перепад давления под мениском
        100
        * 2
        * 0.075
        / (1000 * 10 * 50e-6),  # 048 Капиллярный подъём при полном смачивании
        1e6 * 2 * 0.072 * 0.5 / 1200,  # 049 Радиус по подъёму с учётом угла
        degrees(acos(2 * 6 / 24)),  # 050 Определение угла из отношения высот
        (0.5 - 0.2) / (0.8 - 0.2),  # 051 Нормировка на доступный интервал насыщения
        0.15 + 0.6 * (0.85 - 0.15),  # 052 Обратное преобразование насыщенности
        (0.52 - 0.4) / (1 - 0.4),  # 053 Остаточная насыщенность из линейной нормировки
        1,  # 054 Выбор насыщенной ветви ниже порога входа
        (72 / 8) ** (-0.5),  # 055 Степенная ветвь капиллярной кривой
        log(0.8 / 0.2) / log(40 / 10),  # 056 Устранение неизвестного порога отношением
        5
        * sqrt(
            0.9 / (0.325 - 0.1)
        ),  # 057 Переход от фактической насыщенности к давлению
        (1 + (0.1 * 7.5) ** 2) ** (-0.5),  # 058 Прямое вычисление по ван Генухтену
        sqrt(1 / 0.6**2 - 1) / 20,  # 059 Положительный корень при обращении модели
        15
        * sqrt(
            0.128 * 100 / (25 * 0.2)
        ),  # 060 Масштабирование между подобными образцами
        36 / 240,  # 061 Определение относительной проницаемости
        125 * 0.32,  # 062 Переход к фазовой проницаемости нефти
        18 / 0.12 * 0.46,  # 063 Общая абсолютная проницаемость в двух опытах
        1
        - (20 + 50)
        / 100,  # 064 Сумма относительных проницаемостей не обязана равняться единице
        2e-12 * 0.25 * 2e5 / 0.001 * 1000,  # 065 Фазовый поток и переход к миллиметрам
        2e-5 * 0.001 * 0.1 / 1e-13 / 1000,  # 066 Перепад давления для заданного потока
        1.2 * 0.45 / 0.18,  # 067 Компенсация изменения подвижности перепадом
        (0.2 / 1) / (0.5 / 5),  # 068 Отношение подвижностей при общем градиенте
        100
        / (1 + (0.60 / 3) / (0.15 / 0.5)),  # 069 Обводнённость из двух фазовых расходов
        (0.8 / 0.2) * 0.3 / 6,  # 070 Восстановление kr по доле воды и вязкостям
        1 / 0.025,  # 071 Взаимно обратные удельные характеристики
        1000 / 80,  # 072 Переход к миллисименсам
        100 * (1 / 0.4 - 1),  # 073 Относительное изменение обратной характеристики
        8 * 0.1 / 0.002,  # 074 Сопротивление цилиндрического образца
        1.5 / 1.25**2,  # 075 Исключение общей характеристики материала
        250 * 3.1416 * 0.02**2 / 0.05,  # 076 Геометрия керна и приведение длин к СИ
        15 * 0.08 / 0.2,  # 077 Кажущееся сопротивление по четырёхэлектродной схеме
        36 * 50 / 120,  # 078 Восстановление сигнала в милливольтах
        18 * 80 / 24,  # 079 Определение геометрического коэффициента
        100 * (1.1 / 0.8 - 1),  # 080 Совместное влияние двух систематических ошибок
        1 / (2500 * 0.0001),  # 081 Перевод проводимости пластовой воды в СИ
        14 * 10000 / 4000,  # 082 Водонасыщенная порода и проводимость воды
        10000 * 12 / 24,  # 083 Обратное определение минерализационного индикатора
        1600 * 20 / 8,  # 084 Равенство сопротивлений двух водонасыщенных пород
        (365 - 240) / 0.5,  # 085 Дифференциальное время на базе зонда
        1e6 / 200,  # 086 Скорость из обратной медленности
        0.3048 / 76.2e-6,  # 087 Переход от микросекунд на фут к скорости
        5 / (3 / 3000 + 2 / 5000),  # 088 Сложение времён вдоль луча
        0.6 / (150e-6 + 1 / 20000),  # 089 Ошибка первого вступления на один цикл
        0.001
        / (
            0.8 / 3200 - 0.8 / 4000
        ),  # 090 Частота по расхождению истинной и кажущейся скоростей
        2500 * 2000**2 / 1e9,  # 091 Модуль сдвига по поперечной волне
        (2**2 - 2) / (2 * (2**2 - 1)),  # 092 Безразмерное отношение скоростей
        2.5 * (4.5**2 - 4 * 2.4**2 / 3),  # 093 Объёмный модуль по скоростям двух волн
        sqrt(
            (24 + 4 * 12 / 3) * 1e9 / 2500
        ),  # 094 Продольный модуль и извлечение скорости
        sqrt(3600),  # 095 Пуассоновская неопределённость гамма-каротажа
        100 / sqrt(1600),  # 096 Относительная погрешность ядерного измерения
        1 / (0.02**2 * 250),  # 097 Длительность экспозиции для заданной точности
        960 / 2**3,  # 098 Контроль распада источника без фона
        24 / log2(1 / 0.125),  # 099 Период полураспада трассера
        (55 - 22 - 0.4 * 22.5)
        / 0.8,  # 100 Разделение теплового профиля на два интервала
    ]
    with (ROOT / "DATASET_AUDIT.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == len(checks) == 100
    for n, (record, value) in enumerate(zip(records, checks), 1):
        assert record["id"] == f"petro100_ru_{n:03}"
        assert abs(value - float(record["answer"])) <= float(
            record["tolerance"] or "1e-12"
        )
        assert value == pytest.approx(float(record["recalculated"]), rel=1e-10)
