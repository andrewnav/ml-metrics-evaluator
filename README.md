# Projeto Final - Cálculo de Métricas de Avaliação

Este projeto implementa funções para calcular métricas de avaliação de classificadores binários
(como acurácia, sensibilidade (recall), especificidade, precisão e F1-score) a partir de uma matriz de confusão.

**Arquivos principais**:
- `src/metrics.py`: implementação das métricas.
- `run_metrics.py`: CLI para calcular e exibir métricas a partir de uma matriz de confusão (valores ou CSV).
- `data/confusion_matrix.csv`: exemplo de matriz de confusão.
- `tests/test_metrics.py`: testes unitários com pytest.

Instruções rápidas:
1. Crie e ative ambiente virtual:
   ```bash
   python -m venv .venv
   source .venv/bin/activate    # Linux / macOS
   .\.venv\Scripts\activate   # Windows PowerShell
   ```
2. Instalar dependências:
   ```bash
   pip install -r requirements.txt
   ```
3. Executar exemplo:
   ```bash
   python run_metrics.py --vp 50 --vn 35 --fp 5 --fn 10
   ou pelo CSV: --csv data/confusion_matrix.csv
   ```
4. Rodar testes:
   ```bash
   pytest -q
   ```

