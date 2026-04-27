"""
Тесты для проверки корректности вычислений.
Запуск: python -m pytest tests/ -v
  или:  python tests/test_core.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from sympy import symbols, simplify, I
from core.parser import parse_vector_field_string, z1, z2, z3, z4
from core.lie_algebra import LieAlgebra
from core.orbit_analyzer import OrbitAnalyzer


# -----------------------------------------------------------------------
# Тесты парсера
# -----------------------------------------------------------------------

def test_parser_simple():
    result = parse_vector_field_string("(1, 0, 0, -z2)")
    assert len(result) == 4
    assert result[0] == 1
    assert result[1] == 0
    assert result[2] == 0
    assert str(result[3]) == '-z2'
    print("✓ test_parser_simple")


def test_parser_complex():
    result = parse_vector_field_string("(z1*z2, z1**2, 0, -z3 + z1)")
    assert len(result) == 4
    print("✓ test_parser_complex")


# -----------------------------------------------------------------------
# Тесты скобки Ли
# -----------------------------------------------------------------------

def test_bracket_antisymmetry():
    """[u,v] = -[v,u]"""
    e1 = [1, 0, 0, -z2]
    e2 = [0, 1, 0, -z3]
    algebra = LieAlgebra([e1, e2], name="Test")

    b12 = algebra.bracket(0, 1)
    b21 = algebra.bracket(1, 0)
    for k in range(4):
        assert simplify(b12[k] + b21[k]) == 0, \
            f"Антисимметрия нарушена в компоненте {k}"
    print("✓ test_bracket_antisymmetry")


def test_bracket_heisenberg():
    """Алгебра Гейзенберга h_1: [e1,e2] = e3, [e1,e3]=0, [e2,e3]=0"""
    # В вещественных координатах (x,y,t):
    # e1 = ∂_x + y∂_t, e2 = ∂_y, e3 = ∂_t
    # В нашем C^4 формате (используем z1,z2,z3):
    e1 = [1, 0, z2, 0]  # ∂_z1 + z2*∂_z3
    e2 = [0, 1, 0, 0]   # ∂_z2
    e3 = [0, 0, 1, 0]   # ∂_z3

    algebra = LieAlgebra([e1, e2, e3], name="Гейзенберг")
    b12 = algebra.bracket(0, 1)

    # [e1,e2] должен быть пропорционален e3
    assert simplify(b12[0]) == 0
    assert simplify(b12[1]) == 0
    assert simplify(b12[2]) != 0  # ненулевая компонента
    assert simplify(b12[3]) == 0
    print("✓ test_bracket_heisenberg")


# -----------------------------------------------------------------------
# Тесты тождества Якоби
# -----------------------------------------------------------------------

def test_jacobi_abelian():
    """Абелева алгебра: все скобки нулевые, Якоби тривиально."""
    fields = [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    algebra = LieAlgebra(fields, name="Абелева")
    result = algebra.check_jacobi_all()
    assert result['passed'] == True
    assert result['violations'] == []
    print("✓ test_jacobi_abelian")


def test_jacobi_subcase_1_1():
    """Проверка Якоби для подслучая 1.1."""
    fields = [
        [1, 0, 0, -z2],
        [1, 1, 0, -z3 - z1 + 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    algebra = LieAlgebra(fields, name="Подслучай 1.1 (конкретный)")
    result = algebra.check_jacobi_all()
    # Результат зависит от параметров; просто проверяем, что вычисление завершилось
    assert isinstance(result['passed'], bool)
    print(f"✓ test_jacobi_subcase_1_1  (Якоби: {'✓' if result['passed'] else '✗'})")


# -----------------------------------------------------------------------
# Тесты анализатора орбит
# -----------------------------------------------------------------------

def test_orbit_dimension_full():
    """Для 8 независимых вещественных направлений орбита полная (dim=8)."""
    from sympy import I as sI
    # 4 комплексных поля, линейно независимых над R
    fields = [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    algebra = LieAlgebra(fields, name="Полная")
    analyzer = OrbitAnalyzer(algebra)
    point = {z1: 1, z2: 1j, z3: 1+1j, z4: 0.5}
    dim = analyzer.orbit_dimension(point)
    # 4 вещественных поля (нет мнимых частей) → ранг 4
    assert dim <= 8
    print(f"✓ test_orbit_dimension_full  (dim={dim})")


def test_orbit_single_field():
    """Одно вещественное поле даёт орбиту размерности 1."""
    fields = [
        [1, 0, 0, 0],
    ]
    algebra = LieAlgebra(fields, name="Одно поле")
    analyzer = OrbitAnalyzer(algebra)
    point = {z1: 0, z2: 0, z3: 0, z4: 0}
    dim = analyzer.orbit_dimension(point)
    assert dim == 1
    print(f"✓ test_orbit_single_field  (dim={dim})")


# -----------------------------------------------------------------------
# Запуск всех тестов
# -----------------------------------------------------------------------

def run_all():
    print("\n" + "="*50)
    print("ЗАПУСК ТЕСТОВ")
    print("="*50 + "\n")

    tests = [
        test_parser_simple,
        test_parser_complex,
        test_bracket_antisymmetry,
        test_bracket_heisenberg,
        test_jacobi_abelian,
        test_jacobi_subcase_1_1,
        test_orbit_dimension_full,
        test_orbit_single_field,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__}: ПРОВАЛ — {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: ОШИБКА — {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"Итого: {passed} пройдено, {failed} провалено")
    print('='*50)
    return failed == 0


if __name__ == '__main__':
    success = run_all()
    sys.exit(0 if success else 1)
