"""
Точка входа в программный комплекс классификации алгебр Ли.

Режимы запуска:
  python main.py                        — графический интерфейс (GUI)
  python main.py --cli [опции]          — интерфейс командной строки
  python main.py --cli --help           — справка по CLI

Примеры CLI:
  python main.py --cli --file algebra.json --jacobi --table
  python main.py --cli --subcase 1.1 --jacobi
  python main.py --cli --batch-subcases
  python main.py --cli --file algebra.json --orbit "1,1j,0,0" --levi
"""

import sys
import os

# Добавляем корень проекта в путь для импортов
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    args = sys.argv[1:]

    if '--cli' in args:
        # Удаляем флаг --cli и передаём остальное в CLI
        cli_args = [a for a in args if a != '--cli']
        from ui.cli import run_cli
        run_cli(cli_args)
    else:
        # GUI режим
        try:
            from ui.gui import run_gui
            run_gui()
        except ImportError as e:
            print(f"Ошибка запуска GUI: {e}")
            print("Убедитесь, что установлен tkinter.")
            print("Для CLI используйте: python main.py --cli --help")
            sys.exit(1)


if __name__ == '__main__':
    main()
