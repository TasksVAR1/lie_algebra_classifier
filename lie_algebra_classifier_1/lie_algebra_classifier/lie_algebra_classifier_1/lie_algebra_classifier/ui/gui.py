"""
Модуль графического интерфейса (GUI).
Реализован на tkinter. Обеспечивает:
  - Загрузку конфигурации из файла
  - Ввод полей вручную
  - Вывод таблицы коммутаторов
  - Проверку тождества Якоби
  - Анализ орбит
  - Пакетную обработку
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import json
from sympy import symbols

from core.parser import (
    parse_vector_field_string, parse_fields_from_dict,
    load_from_json, parse_config,
    z1, z2, z3, z4
)
from core.lie_algebra import LieAlgebra
from core.orbit_analyzer import OrbitAnalyzer
from core.batch_processor import BatchProcessor, BUILTIN_SUBCASES

COORDS = [z1, z2, z3, z4]

# -----------------------------------------------------------------------
# Цветовая схема
# -----------------------------------------------------------------------
COLORS = {
    'bg':           '#1a1a2e',
    'sidebar':      '#16213e',
    'panel':        '#0f3460',
    'accent':       '#e94560',
    'accent2':      '#533483',
    'text':         '#eaeaea',
    'text_dim':     '#8892a4',
    'success':      '#4ecca3',
    'warning':      '#f5a623',
    'error':        '#e94560',
    'input_bg':     '#0d1b2a',
    'input_border': '#2a3f5f',
    'table_head':   '#0f3460',
    'table_row1':   '#1a1a2e',
    'table_row2':   '#16213e',
}

FONT_MONO  = ('Consolas', 10)
FONT_LABEL = ('Segoe UI', 10)
FONT_HEAD  = ('Segoe UI', 12, 'bold')
FONT_TITLE = ('Segoe UI', 16, 'bold')


class LieAlgebraGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Классификатор Алгебр Ли")
        self.root.geometry("1200x750")
        self.root.configure(bg=COLORS['bg'])
        self.root.minsize(900, 600)

        self.algebra = None
        self.analyzer = None
        self.field_entries = []

        self._build_layout()

    # ------------------------------------------------------------------
    # Построение интерфейса
    # ------------------------------------------------------------------

    def _build_layout(self):
        # Заголовок
        header = tk.Frame(self.root, bg=COLORS['panel'], height=55)
        header.pack(fill='x', side='top')
        header.pack_propagate(False)

        tk.Label(
            header,
            text="⊕  Классификатор Алгебр Ли",
            font=FONT_TITLE,
            bg=COLORS['panel'],
            fg=COLORS['text']
        ).pack(side='left', padx=20, pady=12)

        tk.Label(
            header,
            text="Анализ орбит | Скобка Ли | Форма Леви",
            font=('Segoe UI', 9),
            bg=COLORS['panel'],
            fg=COLORS['text_dim']
        ).pack(side='right', padx=20, pady=18)

        # Основной контейнер
        main = tk.Frame(self.root, bg=COLORS['bg'])
        main.pack(fill='both', expand=True)

        # Левая панель (ввод)
        self.left_frame = tk.Frame(main, bg=COLORS['sidebar'], width=380)
        self.left_frame.pack(side='left', fill='y', padx=0, pady=0)
        self.left_frame.pack_propagate(False)

        # Правая панель (вывод)
        self.right_frame = tk.Frame(main, bg=COLORS['bg'])
        self.right_frame.pack(side='right', fill='both', expand=True)

        self._build_left_panel()
        self._build_right_panel()

    def _build_left_panel(self):
        lf = self.left_frame

        # Вкладки ввода
        self.input_notebook = ttk.Notebook(lf)
        self.input_notebook.pack(fill='both', expand=True, padx=8, pady=8)

        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=COLORS['sidebar'])
        style.configure('TNotebook.Tab', background=COLORS['panel'],
                        foreground=COLORS['text'], padding=[8, 4])
        style.map('TNotebook.Tab',
                  background=[('selected', COLORS['accent2'])])

        # Вкладка ручного ввода
        tab_manual = tk.Frame(self.input_notebook, bg=COLORS['sidebar'])
        self.input_notebook.add(tab_manual, text='  Поля  ')
        self._build_manual_input(tab_manual)

        # Вкладка загрузки файла
        tab_file = tk.Frame(self.input_notebook, bg=COLORS['sidebar'])
        self.input_notebook.add(tab_file, text='  Файл  ')
        self._build_file_input(tab_file)

        # Вкладка подслучаев
        tab_sub = tk.Frame(self.input_notebook, bg=COLORS['sidebar'])
        self.input_notebook.add(tab_sub, text='  Подслучаи  ')
        self._build_subcases_input(tab_sub)

        # Вкладка анализа орбит
        tab_orbit = tk.Frame(self.input_notebook, bg=COLORS['sidebar'])
        self.input_notebook.add(tab_orbit, text='  Орбита  ')
        self._build_orbit_input(tab_orbit)

    def _label(self, parent, text, font=FONT_LABEL, fg=None):
        return tk.Label(
            parent, text=text, font=font,
            bg=COLORS['sidebar'], fg=fg or COLORS['text_dim']
        )

    def _entry(self, parent, default=''):
        e = tk.Entry(
            parent,
            font=FONT_MONO,
            bg=COLORS['input_bg'],
            fg=COLORS['text'],
            insertbackground=COLORS['accent'],
            relief='flat',
            bd=4
        )
        e.insert(0, default)
        return e

    def _button(self, parent, text, command, color=None):
        return tk.Button(
            parent, text=text, command=command,
            font=FONT_LABEL,
            bg=color or COLORS['accent'],
            fg='white',
            activebackground=COLORS['accent2'],
            activeforeground='white',
            relief='flat',
            cursor='hand2',
            padx=10, pady=5
        )

    # ------------------------------------------------------------------
    # Вкладка ручного ввода
    # ------------------------------------------------------------------

    def _build_manual_input(self, parent):
        tk.Label(parent, text="Количество базисных полей:",
                 font=FONT_LABEL, bg=COLORS['sidebar'],
                 fg=COLORS['text_dim']).pack(anchor='w', padx=10, pady=(10, 0))

        ctrl_frame = tk.Frame(parent, bg=COLORS['sidebar'])
        ctrl_frame.pack(fill='x', padx=10, pady=4)

        self.dim_var = tk.IntVar(value=5)
        dim_spin = tk.Spinbox(
            ctrl_frame, from_=2, to=10,
            textvariable=self.dim_var,
            width=4,
            font=FONT_MONO,
            bg=COLORS['input_bg'],
            fg=COLORS['text'],
            buttonbackground=COLORS['panel'],
            relief='flat'
        )
        dim_spin.pack(side='left')
        self._button(ctrl_frame, "Применить", self._rebuild_fields,
                     color=COLORS['panel']).pack(side='left', padx=8)

        tk.Label(parent, text="Название алгебры:",
                 font=FONT_LABEL, bg=COLORS['sidebar'],
                 fg=COLORS['text_dim']).pack(anchor='w', padx=10, pady=(8, 0))
        self.name_entry = self._entry(parent, "Моя алгебра Ли")
        self.name_entry.pack(fill='x', padx=10, pady=2)

        tk.Label(parent, text="Формат: (f1, f2, f3, f4)  — выражения от z1,z2,z3,z4",
                 font=('Segoe UI', 8), bg=COLORS['sidebar'],
                 fg=COLORS['text_dim']).pack(anchor='w', padx=10)

        # Канвас с прокруткой для полей
        self.fields_canvas = tk.Canvas(parent, bg=COLORS['sidebar'],
                                       highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient='vertical',
                                  command=self.fields_canvas.yview)
        self.fields_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.fields_canvas.pack(fill='both', expand=True, padx=10)

        self.fields_inner = tk.Frame(self.fields_canvas, bg=COLORS['sidebar'])
        self.canvas_window = self.fields_canvas.create_window(
            (0, 0), window=self.fields_inner, anchor='nw'
        )
        self.fields_inner.bind('<Configure>', self._on_fields_configure)

        self._build_field_entries(5)

        btn_frame = tk.Frame(parent, bg=COLORS['sidebar'])
        btn_frame.pack(fill='x', padx=10, pady=8)
        self._button(btn_frame, "▶  Загрузить", self._load_manual).pack(
            side='left', fill='x', expand=True)
        self._button(btn_frame, "⊘  Очистить", self._clear_fields,
                     color=COLORS['panel']).pack(side='left', padx=4)

    def _on_fields_configure(self, event):
        self.fields_canvas.configure(
            scrollregion=self.fields_canvas.bbox('all')
        )
        self.fields_canvas.itemconfig(
            self.canvas_window, width=self.fields_canvas.winfo_width()
        )

    def _build_field_entries(self, n):
        for widget in self.fields_inner.winfo_children():
            widget.destroy()
        self.field_entries = []

        defaults = [
            "(1, 0, 0, -z2)",
            "(0, 1, 0, 0)",
            "(0, 0, 1, 0)",
            "(0, 0, 0, 1)",
            "(z1, 0, 0, -z3)",
        ]

        for i in range(n):
            row = tk.Frame(self.fields_inner, bg=COLORS['sidebar'])
            row.pack(fill='x', pady=2)
            tk.Label(row, text=f"e{i+1} =",
                     font=FONT_MONO, width=5,
                     bg=COLORS['sidebar'], fg=COLORS['accent']).pack(side='left')
            default = defaults[i] if i < len(defaults) else "(0, 0, 0, 0)"
            e = self._entry(row, default)
            e.pack(side='left', fill='x', expand=True)
            self.field_entries.append(e)

    def _rebuild_fields(self):
        n = self.dim_var.get()
        self._build_field_entries(n)

    def _clear_fields(self):
        for e in self.field_entries:
            e.delete(0, 'end')

    def _load_manual(self):
        fields = []
        name = self.name_entry.get() or "Алгебра Ли"
        for i, e in enumerate(self.field_entries):
            raw = e.get().strip()
            if not raw:
                continue
            try:
                components = parse_vector_field_string(raw)
                fields.append(components)
            except ValueError as ex:
                messagebox.showerror("Ошибка ввода",
                                     f"Поле e{i+1}: {ex}")
                return
        if len(fields) < 2:
            messagebox.showwarning("Предупреждение",
                                   "Введите не менее двух базисных полей.")
            return
        self._create_algebra(fields, name)

    # ------------------------------------------------------------------
    # Вкладка файла
    # ------------------------------------------------------------------

    def _build_file_input(self, parent):
        tk.Label(parent, text="Загрузка конфигурации из JSON-файла",
                 font=FONT_HEAD, bg=COLORS['sidebar'],
                 fg=COLORS['text']).pack(anchor='w', padx=10, pady=(14, 4))

        self._button(parent, "📂  Выбрать файл...",
                     self._browse_file).pack(padx=10, pady=4, fill='x')

        self.file_path_var = tk.StringVar(value="Файл не выбран")
        tk.Label(parent, textvariable=self.file_path_var,
                 font=('Segoe UI', 8), bg=COLORS['sidebar'],
                 fg=COLORS['text_dim'], wraplength=340).pack(
            padx=10, anchor='w')

        separator = tk.Frame(parent, bg=COLORS['input_border'], height=1)
        separator.pack(fill='x', padx=10, pady=12)

        tk.Label(parent, text="Шаблон JSON-файла:",
                 font=FONT_LABEL, bg=COLORS['sidebar'],
                 fg=COLORS['text_dim']).pack(anchor='w', padx=10)

        example = '''{
  "mode": "fields",
  "name": "Подслучай 1.1",
  "fields": {
    "e1": "(1, 0, 0, -z2)",
    "e2": "(0, 1, 0, -z3)",
    "e3": "(0, 0, 1, 0)",
    "e4": "(0, 0, 0, 1)",
    "e5": "(z1, 0, 0, 0)"
  }
}'''
        txt = scrolledtext.ScrolledText(
            parent, height=12, font=('Consolas', 8),
            bg=COLORS['input_bg'], fg=COLORS['text_dim'],
            relief='flat', wrap='none'
        )
        txt.insert('1.0', example)
        txt.configure(state='disabled')
        txt.pack(fill='both', expand=True, padx=10, pady=4)

        self._button(parent, "💾  Сохранить шаблон",
                     self._save_template,
                     color=COLORS['panel']).pack(padx=10, pady=4, fill='x')

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Выберите файл конфигурации",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not path:
            return
        self.file_path_var.set(path)
        try:
            config = load_from_json(path)
            mode, name, data = parse_config(config)
            if mode == 'fields':
                self._create_algebra(data, name)
            elif mode == 'constants':
                dim = config.get('dim', 7)
                self._create_algebra_from_constants(data, name, dim)
        except Exception as ex:
            messagebox.showerror("Ошибка загрузки", str(ex))

    def _save_template(self):
        path = filedialog.asksaveasfilename(
            defaultextension='.json',
            filetypes=[("JSON files", "*.json")]
        )
        if not path:
            return
        template = {
            "mode": "fields",
            "name": "Моя алгебра Ли",
            "fields": {
                "e1": "(1, 0, 0, -z2)",
                "e2": "(0, 1, 0, -z3)",
                "e3": "(0, 0, 1, 0)",
                "e4": "(0, 0, 0, 1)",
                "e5": "(z1, 0, 0, 0)"
            }
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(template, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("Сохранено", f"Шаблон сохранён:\n{path}")

    # ------------------------------------------------------------------
    # Вкладка подслучаев
    # ------------------------------------------------------------------

    def _build_subcases_input(self, parent):
        tk.Label(parent, text="Встроенные подслучаи (из статьи)",
                 font=FONT_HEAD, bg=COLORS['sidebar'],
                 fg=COLORS['text']).pack(anchor='w', padx=10, pady=(14, 4))

        for key, sc in BUILTIN_SUBCASES.items():
            frm = tk.Frame(parent, bg=COLORS['panel'],
                           relief='flat', bd=1)
            frm.pack(fill='x', padx=10, pady=3)

            tk.Label(frm, text=sc['name'], font=('Segoe UI', 9, 'bold'),
                     bg=COLORS['panel'], fg=COLORS['text']).pack(
                anchor='w', padx=8, pady=(5, 0))
            tk.Label(frm, text=sc.get('description', '')[:60],
                     font=('Segoe UI', 8), bg=COLORS['panel'],
                     fg=COLORS['text_dim']).pack(anchor='w', padx=8)

            btn_row = tk.Frame(frm, bg=COLORS['panel'])
            btn_row.pack(fill='x', padx=8, pady=4)

            k = key  # capture
            self._button(btn_row, "Загрузить",
                         lambda kk=k: self._load_subcase(kk),
                         color=COLORS['accent2']).pack(side='left')
            self._button(btn_row, "Анализ",
                         lambda kk=k: self._analyze_subcase(kk),
                         color=COLORS['panel']).pack(side='left', padx=4)

        tk.Frame(parent, bg=COLORS['sidebar'], height=8).pack()
        self._button(parent, "⚙  Пакетный анализ всех подслучаев",
                     self._batch_subcases).pack(padx=10, pady=4, fill='x')

    def _load_subcase(self, key):
        sc = BUILTIN_SUBCASES[key]
        self._create_algebra(sc['fields'], sc['name'])
        messagebox.showinfo("Загружено", f"Загружен подслучай:\n{sc['name']}")

    def _analyze_subcase(self, key):
        self._log_clear()
        self._log(f"Анализ подслучая: {BUILTIN_SUBCASES[key]['name']}\n")

        def run():
            bp = BatchProcessor()
            result = bp.analyze_subcase(key)
            self.root.after(0, lambda: self._display_subcase_result(result))

        threading.Thread(target=run, daemon=True).start()
        self._log("Вычисление... ⏳\n")

    def _display_subcase_result(self, result):
        self._log(f"✓ {result['name']}\n")
        j = result.get('jacobi', {})
        self._log(f"Тождество Якоби: {'✓ Выполнено' if j.get('passed') else '✗ Нарушено'}\n")
        if result.get('orbit_dim') is not None:
            self._log(f"Размерность орбиты: {result['orbit_dim']}\n")
            self._log(f"Гиперповерхность: {'Да' if result['is_hypersurface'] else 'Нет'}\n")

    def _batch_subcases(self):
        self._log_clear()
        self._log("Пакетный анализ подслучаев...\n\n")

        def run():
            bp = BatchProcessor()
            results = bp.analyze_all_subcases(
                progress_callback=lambda cur, tot, nm:
                self.root.after(0, lambda: self._log(f"[{cur+1}/{tot}] {nm}\n"))
            )
            text = bp.format_batch_results(results)
            self.root.after(0, lambda: self._log("\n" + text))

        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------------
    # Вкладка анализа орбиты
    # ------------------------------------------------------------------

    def _build_orbit_input(self, parent):
        tk.Label(parent, text="Точка p ∈ C⁴ для анализа орбиты",
                 font=FONT_HEAD, bg=COLORS['sidebar'],
                 fg=COLORS['text']).pack(anchor='w', padx=10, pady=(14, 4))

        tk.Label(parent, text="Введите значения координат (числа или выражения):",
                 font=('Segoe UI', 8), bg=COLORS['sidebar'],
                 fg=COLORS['text_dim']).pack(anchor='w', padx=10)

        self.orbit_entries = []
        defaults = ['1', '1j', '1+1j', '0.5j']
        for i, coord in enumerate(['z₁', 'z₂', 'z₃', 'z₄']):
            row = tk.Frame(parent, bg=COLORS['sidebar'])
            row.pack(fill='x', padx=10, pady=2)
            tk.Label(row, text=f"{coord} =", font=FONT_MONO, width=6,
                     bg=COLORS['sidebar'], fg=COLORS['accent']).pack(side='left')
            e = self._entry(row, defaults[i])
            e.pack(side='left', fill='x', expand=True)
            self.orbit_entries.append(e)

        separator = tk.Frame(parent, bg=COLORS['input_border'], height=1)
        separator.pack(fill='x', padx=10, pady=10)

        self._button(parent, "📐  Вычислить орбиту",
                     self._compute_orbit).pack(padx=10, pady=3, fill='x')
        self._button(parent, "∂  Проверка Леви",
                     self._compute_levi,
                     color=COLORS['accent2']).pack(padx=10, pady=3, fill='x')

        separator2 = tk.Frame(parent, bg=COLORS['input_border'], height=1)
        separator2.pack(fill='x', padx=10, pady=10)

        tk.Label(parent, text="Перебор точек для поиска невырожденных орбит:",
                 font=('Segoe UI', 8), bg=COLORS['sidebar'],
                 fg=COLORS['text_dim']).pack(anchor='w', padx=10)

        scan_row = tk.Frame(parent, bg=COLORS['sidebar'])
        scan_row.pack(fill='x', padx=10, pady=2)
        tk.Label(scan_row, text="N точек:", font=FONT_LABEL,
                 bg=COLORS['sidebar'], fg=COLORS['text_dim']).pack(side='left')
        self.scan_n = tk.IntVar(value=5)
        tk.Spinbox(scan_row, from_=2, to=20, textvariable=self.scan_n,
                   width=4, font=FONT_MONO,
                   bg=COLORS['input_bg'], fg=COLORS['text'],
                   buttonbackground=COLORS['panel'],
                   relief='flat').pack(side='left', padx=6)

        self._button(parent, "🔍  Сканировать орбиты",
                     self._scan_orbits,
                     color=COLORS['panel']).pack(padx=10, pady=3, fill='x')

    def _get_point(self):
        """Считывает точку из полей ввода."""
        point = {}
        coord_syms = [z1, z2, z3, z4]
        for i, e in enumerate(self.orbit_entries):
            raw = e.get().strip()
            try:
                val = complex(eval(raw))
                point[coord_syms[i]] = val
            except Exception:
                point[coord_syms[i]] = 0
        return point

    def _compute_orbit(self):
        if self.algebra is None:
            messagebox.showwarning("Предупреждение",
                                   "Сначала загрузите алгебру Ли.")
            return
        if self.analyzer is None:
            messagebox.showwarning("Предупреждение",
                                   "Анализ орбит доступен только для алгебр, "
                                   "заданных векторными полями (mode: fields).")
            return
        point = self._get_point()
        self._log_clear()
        self._log("Вычисление орбиты...\n\n")

        def run():
            analyzer = OrbitAnalyzer(self.algebra)
            report = analyzer.analyze_point(point)
            text = analyzer.format_report(report)
            self.root.after(0, lambda: self._log(text))

        threading.Thread(target=run, daemon=True).start()

    def _compute_levi(self):
        if self.algebra is None:
            messagebox.showwarning("Предупреждение",
                                   "Сначала загрузите алгебру Ли.")
            return
        if self.analyzer is None:
            messagebox.showwarning("Предупреждение",
                                   "Анализ формы Леви доступен только для алгебр, "
                                   "заданных векторными полями (mode: fields).")
            return
        point = self._get_point()
        self._log_clear()
        self._log("Вычисление формы Леви...\n\n")

        def run():
            analyzer = OrbitAnalyzer(self.algebra)
            levi = analyzer.levi_nondegeneracy(point)

            lines = ["Форма Леви:"]
            L = levi.get('levi_matrix')
            if L:
                lines.append(f"Матрица Леви:\n{L}")
            lines.append(f"Ранг: {levi.get('levi_rank')}")
            lines.append(f"Сигнатура: {levi.get('levi_signature')}")
            lines.append(f"Детерминант: {levi.get('levi_det')}")
            nd = levi.get('is_nondegenerate')
            status = "✓ Невырожденная" if nd else ("✗ Вырожденная" if nd is False else "Н/Д")
            lines.append(f"Статус: {status}")

            text = "\n".join(lines)
            self.root.after(0, lambda: self._log(text))

        threading.Thread(target=run, daemon=True).start()

    def _scan_orbits(self):
        if self.algebra is None:
            messagebox.showwarning("Предупреждение",
                                   "Сначала загрузите алгебру Ли.")
            return
        if self.analyzer is None:
            messagebox.showwarning("Предупреждение",
                                   "Сканирование орбит доступно только для алгебр, "
                                   "заданных векторными полями (mode: fields).")
            return
        n = self.scan_n.get()
        self._log_clear()
        self._log(f"Сканирование {n} тестовых точек...\n\n")

        def run():
            import numpy as np
            analyzer = OrbitAnalyzer(self.algebra)
            coord_syms = [z1, z2, z3, z4]
            results = []
            for _ in range(n):
                vals = np.random.uniform(-1, 1, 4) + 1j * np.random.uniform(-1, 1, 4)
                point = {coord_syms[i]: vals[i] for i in range(4)}
                dim = analyzer.orbit_dimension(point)
                results.append((point, dim))

            lines = []
            for p, d in results:
                p_str = {str(k): f"{v:.2f}" for k, v in p.items()}
                hyper = "✓ гиперповерх." if d == 7 else f"dim={d}"
                lines.append(f"p={p_str}  →  {hyper}")

            self.root.after(0, lambda: self._log("\n".join(lines)))

        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------------
    # Правая панель (вывод)
    # ------------------------------------------------------------------

    def _build_right_panel(self):
        rf = self.right_frame

        # Кнопки действий
        btn_bar = tk.Frame(rf, bg=COLORS['bg'])
        btn_bar.pack(fill='x', padx=10, pady=6)

        actions = [
            ("✓  Якоби", self._run_jacobi, COLORS['success']),
            ("⊠  Таблица", self._show_commutator_table, COLORS['panel']),
            ("≡  Константы", self._show_structure_constants, COLORS['panel']),
            ("⊕  Пакет R-W", self._run_rw_batch, COLORS['accent2']),
            ("✗  Очистить лог", self._log_clear, '#3d3d3d'),
        ]
        for text, cmd, color in actions:
            tk.Button(
                btn_bar, text=text, command=cmd,
                font=('Segoe UI', 9, 'bold'),
                bg=color, fg='white',
                activebackground=COLORS['bg'],
                activeforeground='white',
                relief='flat', cursor='hand2',
                padx=10, pady=5
            ).pack(side='left', padx=3)

        # Статусная строка
        self.status_var = tk.StringVar(value="Алгебра не загружена")
        status_bar = tk.Frame(rf, bg=COLORS['panel'], height=28)
        status_bar.pack(fill='x')
        status_bar.pack_propagate(False)
        tk.Label(status_bar, textvariable=self.status_var,
                 font=('Segoe UI', 9), bg=COLORS['panel'],
                 fg=COLORS['text']).pack(side='left', padx=12, pady=4)

        # Notebook для вывода
        self.output_notebook = ttk.Notebook(rf)
        self.output_notebook.pack(fill='both', expand=True, padx=6, pady=4)

        # Вкладка лога
        log_frame = tk.Frame(self.output_notebook, bg=COLORS['bg'])
        self.output_notebook.add(log_frame, text='  Журнал  ')

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            font=FONT_MONO,
            bg=COLORS['bg'],
            fg=COLORS['text'],
            insertbackground=COLORS['accent'],
            relief='flat',
            wrap='none',
            state='disabled'
        )
        self.log_text.pack(fill='both', expand=True, padx=4, pady=4)

        # Теги для цветного вывода
        self.log_text.tag_config('success', foreground=COLORS['success'])
        self.log_text.tag_config('error', foreground=COLORS['error'])
        self.log_text.tag_config('warning', foreground=COLORS['warning'])
        self.log_text.tag_config('accent', foreground=COLORS['accent'])
        self.log_text.tag_config('dim', foreground=COLORS['text_dim'])

        # Вкладка таблицы коммутаторов
        table_frame = tk.Frame(self.output_notebook, bg=COLORS['bg'])
        self.output_notebook.add(table_frame, text='  Таблица  ')
        self._build_table_frame(table_frame)

    def _build_table_frame(self, parent):
        self.table_container = tk.Frame(parent, bg=COLORS['bg'])
        self.table_container.pack(fill='both', expand=True)

        tk.Label(self.table_container,
                 text="Загрузите алгебру и нажмите «⊠ Таблица»",
                 font=FONT_LABEL, bg=COLORS['bg'],
                 fg=COLORS['text_dim']).pack(pady=20)

    # ------------------------------------------------------------------
    # Вспомогательные методы GUI
    # ------------------------------------------------------------------

    def _log(self, text, tag=None):
        self.log_text.configure(state='normal')
        if tag:
            self.log_text.insert('end', text, tag)
        else:
            self.log_text.insert('end', text)
        self.log_text.see('end')
        self.log_text.configure(state='disabled')

    def _log_clear(self):
        self.log_text.configure(state='normal')
        self.log_text.delete('1.0', 'end')
        self.log_text.configure(state='disabled')

    def _create_algebra(self, fields, name):
        try:
            self.algebra = LieAlgebra(fields, name=name)
            self.analyzer = OrbitAnalyzer(self.algebra)
            self.status_var.set(
                f"✓  {name}  |  dim={self.algebra.dim}  |  "
                f"на C⁴ ({len(fields)} полей)"
            )
            self._log(f"Загружена алгебра Ли: {name}\n", 'success')
            self._log(f"Число базисных полей: {len(fields)}\n", 'dim')
            self._log("Нажмите «✓ Якоби» для проверки или «⊠ Таблица» "
                      "для таблицы коммутаторов.\n", 'dim')
        except Exception as ex:
            messagebox.showerror("Ошибка", str(ex))


    def _create_algebra_from_constants(self, C, name, dim):
        """Создаёт алгебру из структурных констант и регистрирует её."""
        try:
            from core.batch_processor import LieAlgebraFromConstants
            self.algebra = LieAlgebraFromConstants(dim, C, name=name)
            self.analyzer = None  # OrbitAnalyzer требует явных полей
            self.status_var.set(
                f"✓  {name}  |  dim={dim}  |  режим: константы"
            )
            self._log(f"Загружена алгебра Ли: {name}\n", 'success')
            self._log(f"Размерность: {dim}  |  задана через структурные константы\n", 'dim')
            self._log("Доступно: «✓ Якоби», «⊠ Таблица», «≡ Константы».\n", 'dim')
            self._log("Анализ орбит для этого режима недоступен — нужны явные векторные поля.\n", 'warning')
        except Exception as ex:
            messagebox.showerror("Ошибка", str(ex))

    # ------------------------------------------------------------------
    # Действия
    # ------------------------------------------------------------------

    def _run_jacobi(self):
        if self.algebra is None:
            messagebox.showwarning("Предупреждение",
                                   "Сначала загрузите алгебру Ли.")
            return
        self._log_clear()
        self._log(f"Проверка тождества Якоби для '{self.algebra.name}'...\n\n",
                  'accent')

        def run():
            result = self.algebra.check_jacobi_all()
            self.root.after(0, lambda: self._display_jacobi(result))

        threading.Thread(target=run, daemon=True).start()
        self._log("Вычисление... ⏳\n", 'dim')

    def _display_jacobi(self, result):
        self._log_clear()
        if result['passed']:
            self._log("✓ Тождество Якоби выполнено для всех троек!\n\n",
                      'success')
            self._log("Алгебра корректно задана.\n", 'success')
        else:
            self._log("✗ Обнаружены нарушения тождества Якоби:\n\n",
                      'error')
            for triple in result['violations']:
                self._log(f"  J({triple[0]},{triple[1]},{triple[2]}) ≠ 0\n",
                          'warning')
                detail = result['details'].get(triple, [])
                for comp_idx, comp in enumerate(detail):
                    if comp != 0:
                        self._log(f"    Компонента {comp_idx+1}: {comp}\n", 'dim')

    def _show_commutator_table(self):
        if self.algebra is None:
            messagebox.showwarning("Предупреждение",
                                   "Сначала загрузите алгебру Ли.")
            return

        for widget in self.table_container.winfo_children():
            widget.destroy()

        n = self.algebra.dim
        tk.Label(self.table_container,
                 text=f"Таблица коммутаторов: {self.algebra.name}",
                 font=FONT_HEAD, bg=COLORS['bg'],
                 fg=COLORS['text']).pack(anchor='w', padx=10, pady=6)
        tk.Label(self.table_container,
                 text="Вычисление...",
                 font=FONT_LABEL, bg=COLORS['bg'],
                 fg=COLORS['text_dim']).pack()

        def run():
            data = self.algebra.commutator_table_data()
            self.root.after(0, lambda: self._render_table(data, n))

        threading.Thread(target=run, daemon=True).start()
        self.output_notebook.select(1)

    def _render_table(self, data, n):
        for widget in self.table_container.winfo_children():
            widget.destroy()

        tk.Label(self.table_container,
                 text=f"Таблица коммутаторов: {self.algebra.name}",
                 font=FONT_HEAD, bg=COLORS['bg'],
                 fg=COLORS['text']).grid(row=0, column=0,
                                         columnspan=n+1,
                                         padx=10, pady=6, sticky='w')

        # Заголовки
        for j in range(n):
            tk.Label(self.table_container, text=f"e{j+1}",
                     font=('Consolas', 9, 'bold'),
                     bg=COLORS['table_head'], fg=COLORS['accent'],
                     width=18, relief='flat', bd=1).grid(
                row=1, column=j+1, padx=1, pady=1)

        for i in range(n):
            tk.Label(self.table_container, text=f"e{i+1}",
                     font=('Consolas', 9, 'bold'),
                     bg=COLORS['table_head'], fg=COLORS['accent'],
                     width=4).grid(row=i+2, column=0, padx=1, pady=1)

            for j in range(n):
                cell_text = data[i][j]
                bg = COLORS['table_row1'] if (i + j) % 2 == 0 else COLORS['table_row2']
                fg = COLORS['success'] if cell_text != "0" else COLORS['text_dim']
                tk.Label(
                    self.table_container,
                    text=cell_text[:30],
                    font=('Consolas', 8),
                    bg=bg, fg=fg,
                    width=18, anchor='w',
                    relief='flat', bd=1
                ).grid(row=i+2, column=j+1, padx=1, pady=1, sticky='we')

    def _show_structure_constants(self):
        if self.algebra is None:
            messagebox.showwarning("Предупреждение",
                                   "Сначала загрузите алгебру Ли.")
            return
        self._log_clear()
        self._log("Вычисление структурных констант...\n\n", 'accent')

        def run():
            try:
                from core.batch_processor import LieAlgebraFromConstants
                if isinstance(self.algebra, LieAlgebraFromConstants):
                    C = self.algebra.C
                else:
                    C = self.algebra.compute_structure_constants()
                n = self.algebra.dim
                lines_out = [f"Структурные константы C^k_{{ij}} для '{self.algebra.name}':\n"]
                found_any = False
                for k in range(n):
                    for i in range(n):
                        for j in range(i + 1, n):
                            val = C[k][i][j]
                            if val != 0:
                                found_any = True
                                lines_out.append(f"  C^{k+1}_{{{i+1},{j+1}}} = {val}")
                if not found_any:
                    lines_out.append("  Все структурные константы равны нулю.")
                text = "\n".join(lines_out)
                self.root.after(0, lambda: self._log(text))
            except Exception as ex:
                self.root.after(0, lambda: self._log(
                    f"Ошибка: {ex}\n", 'error'))

        threading.Thread(target=run, daemon=True).start()

    def _run_rw_batch(self):
        self._log_clear()
        self._log("Пакетный анализ семейств R-W...\n\n", 'accent')

        def run():
            bp = BatchProcessor()
            results = bp.analyze_all_rw(
                progress_callback=lambda cur, tot, nm:
                self.root.after(0, lambda: self._log(
                    f"[{cur+1}/{tot}] {nm}\n", 'dim'))
            )
            text = bp.format_batch_results(results)
            self.root.after(0, lambda: self._log("\n" + text))

        threading.Thread(target=run, daemon=True).start()


def run_gui():
    root = tk.Tk()
    app = LieAlgebraGUI(root)
    root.mainloop()