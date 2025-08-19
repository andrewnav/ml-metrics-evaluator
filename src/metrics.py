"""Módulo com funções para calcular métricas a partir de uma matriz de confusão.

Matriz de confusão binária (notação usada neste projeto):
- VP: Verdadeiro Positivo
- FN: Falso Negativo
- FP: Falso Positivo
- VN: Verdadeiro Negativo

As funções aceitam inteiros ou arrays (numpy) e retornam floats.
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

def _safe_div(numerator, denominator):
    """Divisão segura que retorna np.nan se o denominador for zero."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.true_divide(numerator, denominator)
        if np.isscalar(result):
            if np.isfinite(result):
                return float(result)
            return float('nan')
        return np.where(np.isfinite(result), result, np.nan)

def accuracy(vp: int, vn: int, fp: int, fn: int) -> float:
    """(VP + VN) / (VP + VN + FP + FN)
    Retorna a acurácia (fração de previsões corretas)."""
    total = vp + vn + fp + fn
    return _safe_div(vp + vn, total)

def precision(vp: int, fp: int) -> float:
    """VP / (VP + FP)
    Precisão: dentre as predições positivas, quantas eram corretas."""
    return _safe_div(vp, vp + fp)

def sensitivity(vp: int, fn: int) -> float:
    """VP / (VP + FN)
    Sensibilidade / Recall: dentre os positivos reais, quantos foram detectados."""
    return _safe_div(vp, vp + fn)

def specificity(vn: int, fp: int) -> float:
    """VN / (VN + FP)
    Especificidade: dentre os negativos reais, quantos foram corretamente identificados."""
    return _safe_div(vn, vn + fp)

def f1_score(vp: int, fp: int, fn: int) -> float:
    """F1 = 2 * (precision * recall) / (precision + recall)
    Harmônica entre precisão e recall."""
    p = precision(vp, fp)
    r = sensitivity(vp, fn)
    return _safe_div(2 * p * r, p + r)

def metrics_from_confusion(vp: int, vn: int, fp: int, fn: int) -> Dict[str, float]:
    """Retorna todas as métricas em um dicionário."""
    return {
        'accuracy': accuracy(vp, vn, fp, fn),
        'precision': precision(vp, fp),
        'recall': sensitivity(vp, fn),
        'specificity': specificity(vn, fp),
        'f1_score': f1_score(vp, fp, fn),
        'vp': float(vp),
        'vn': float(vn),
        'fp': float(fp),
        'fn': float(fn),
    }

if __name__ == '__main__':
    # Pequeno exemplo quando executado diretamente
    vp, vn, fp, fn = 50, 40, 5, 10
    print(metrics_from_confusion(vp, vn, fp, fn))
