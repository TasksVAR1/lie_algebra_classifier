# Классификатор Алгебр Ли

Программный комплекс для классификации и анализа алгебр Ли,
действующих на пространстве C^4 голоморфными преобразованиями.

## Структура проекта

```
lie_algebra_classifier/
├── main.py                  # Точка входа (GUI / CLI)
├── requirements.txt
├── core/
│   ├── parser.py            # Модуль синтаксического анализатора
│   ├── lie_algebra.py       # Модуль ядра (скобка Ли, Якоби, константы)
│   ├── orbit_analyzer.py    # Модуль анализатора орбит
│   └── batch_processor.py   # Пакетная обработка (подслучаи, R-W)
├── ui/
│   ├── gui.py               # Графический интерфейс (tkinter)
│   └── cli.py               # Интерфейс командной строки
├── data/
│   ├── subcase_1_1.json     # Пример конфигурации (подслучай 1.1)
│   └── R1_constants.json    # Пример через структурные константы
└── tests/
    └── test_core.py         # Модульные тесты
```

## Установка

```bash
pip install sympy numpy
# tkinter входит в стандартную библиотеку Python
```

## Запуск

### Графический интерфейс (GUI)
```bash
python main.py
```

### Командная строка (CLI)
```bash
# Справка
python main.py --cli --help

# Загрузка из файла + проверка Якоби + таблица коммутаторов
python main.py --cli --file data/subcase_1_1.json --jacobi --table

# Встроенный подслучай
python main.py --cli --subcase 1.1 --jacobi

# Анализ орбиты в точке
python main.py --cli --file data/subcase_1_1.json --orbit "1,1j,0,0"

# Анализ орбиты + форма Леви
python main.py --cli --file data/subcase_1_1.json --orbit "1,1j,0,0" --levi

# Пакетный анализ всех встроенных подслучаев
python main.py --cli --batch-subcases

# Пакетный анализ семейств R-W
python main.py --cli --batch-rw
```

### Тесты
```bash
python tests/test_core.py
```

## Форматы конфигурационного файла

### Режим векторных полей (mode: "fields")
```json
{
  "mode": "fields",
  "name": "Название алгебры",
  "fields": {
    "e1": "(1, 0, 0, -z2)",
    "e2": "(0, 1, 0, -z3)",
    "e3": "(0, 0, 1, 0)",
    "e4": "(0, 0, 0, 1)"
  }
}
```

### Режим структурных констант (mode: "constants")
```json
{
  "mode": "constants",
  "name": "R1",
  "dim": 7,
  "constants": {
    "1,2,5": "1",
    "1,3,6": "1",
    "2,3,7": "1"
  }
}
```
Формат ключа: `"i,j,k"` означает C^k_{ij} = значение.

## Литература

1. Rubin JR, Winternitz P. Solvable Lie algebras with Heisenberg ideals.
   J Phys A Math Gen. 1993; 26:1123–1138.

2. Loboda A.V. On the Orbits of Nilpotent 7-dimensional Lie Algebras
   in 4-dimensional Complex Space. Journal of Siberian Federal University,
   Mathematics and Physics, 2020, Vol. 13, iss. 3, P. 360–372.

3. Атанов А.В., Лобода А.В. О невырожденных орбитах 7-мерных алгебр Ли,
   содержащих 3-мерный абелев идеал. СМФН, 70:4 (2024), 517–532.
