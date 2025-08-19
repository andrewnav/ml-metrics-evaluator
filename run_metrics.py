"""Script principal para calcular métricas a partir de argumentos ou arquivo CSV.

Exemplos de uso:
  python run_metrics.py --vp 50 --fn 10 --fp 5 --vn 35
  python run_metrics.py --csv data/confusion_matrix.csv

O CSV deve conter colunas: VP,FN,FP,VN (pode ter um único registro ou vários).
"""
import argparse
import pandas as pd
from src.metrics import metrics_from_confusion

def parse_args():
    p = argparse.ArgumentParser(description='Calcular métricas a partir de matriz de confusão.')
    p.add_argument('--vp', type=int, help='Verdadeiros positivos')
    p.add_argument('--vn', type=int, help='Verdadeiros negativos')
    p.add_argument('--fp', type=int, help='Falsos positivos')
    p.add_argument('--fn', type=int, help='Falsos negativos')
    p.add_argument('--csv', type=str, help='Caminho para CSV com colunas VP,FN,FP,VN')
    p.add_argument('--out', type=str, help='Salvar resultados em CSV (opcional)')
    return p.parse_args()

def main():
    args = parse_args()

    rows = []
    if args.csv:
        df = pd.read_csv(args.csv)
        # Espera colunas VP,FN,FP,VN
        for _, r in df.iterrows():
            rows.append((int(r['VP']), int(r['VN']), int(r['FP']), int(r['FN'])))
    else:
        if None in (args.vp, args.vn, args.fp, args.fn):
            raise SystemExit('Informe VP,VN,FP,FN ou um CSV. Use --help para detalhes.')
        rows.append((args.vp, args.vn, args.fp, args.fn))

    results = []
    for vp, vn, fp, fn in rows:
        m = metrics_from_confusion(vp, vn, fp, fn)
        results.append(m)
        print('Matriz de Confusão: VP={} VN={} FP={} FN={}'.format(vp, vn, fp, fn))
        dfm = pd.DataFrame([m])
        print(dfm.T)
        print('\n')

    if args.out:
        outdf = pd.DataFrame(results)
        outdf.to_csv(args.out, index=False)
        print('Salvo em', args.out)

if __name__ == '__main__':
    main()
