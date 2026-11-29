"""
Interface do Projeto Final de IA, integrada ao sistema já feito.

Usa o MESMO código do Diário (experimentos.py): o Perceptron escrito pela equipe e a MLP, treinados com os
30 atributos nos dois cenários (sem e com G1 e G2). Lê também as tabelas geradas pelos experimentos
(pasta resultados) para mostrar a confiabilidade e os fatores mais importantes.
Só usa bibliotecas que o projeto já usa (biblioteca padrão + pandas + scikit-learn).

Como executar (na pasta ProjetoFinal, com o .venv ativo, depois de rodar experimentos.py uma vez):
    python app_demo.py
O navegador abre em http://127.0.0.1:8000  (Ctrl+C no terminal para encerrar).
"""
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from experimentos import CENARIOS, PerceptronProprio, carregar, novo_mlp, novo_preprocessador, separar_xy

R = "resultados"
dados = carregar()
X_all = dados.drop(columns=["G3", "resultado"])
NUM = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]
CHAVE = ["failures", "higher", "school", "studytime", "Medu", "Fedu"]

# ---------------------------------------------------------------- modelos (os mesmos do Diário)
print("Treinando os modelos com os 649 estudantes (alguns segundos)...")
MOD = {}
for cen, com_notas in CENARIOS.items():
    X, y = separar_xy(dados, com_notas)
    prep = novo_preprocessador(X)
    Xt = prep.fit_transform(X)
    MOD[cen] = {"cols": list(X.columns), "prep": prep,
                "mlp": novo_mlp(42).fit(Xt, y), "per": PerceptronProprio(0.1, 50, 42).fit(Xt, y)}

# ---------------------------------------------------------------- resultados dos experimentos
def ler(nome):
    p = f"{R}/{nome}"
    return pd.read_csv(p) if os.path.exists(p) else None


E2, E8, E6 = ler("e2_30_sementes.csv"), ler("e8_regra_limiar.csv"), ler("e6_permutacao_resumo.csv")


def confiabilidade(cen):
    if E2 is None or E8 is None:
        return None
    r = {}
    for k, nome in (("per", "Perceptron próprio"), ("mlp", "MLP (100)")):
        d = E2[(E2.cenario == cen) & (E2.modelo == nome)]
        r[k] = [round(d.recall_reprov.mean(), 3), round(d.acuracia.mean(), 3)]
    d = E8[(E8.cenario == cen) & (E8.semente != 42)]
    r["regra"] = [round(d.recall_reprov.mean(), 3), round(d.acuracia.mean(), 3)]
    return r


def importancia(cen):
    if E6 is None:
        return None
    t = E6[(E6.cenario == cen) & (E6.modelo == "MLP (100)")].sort_values("queda_auc_media", ascending=False).head(5)
    return [[r.variavel, round(r.queda_auc_media, 3), round(r.pct_divisoes_auc_positiva)] for r in t.itertuples()]


def meta():
    campos = []
    for c in X_all.columns:
        if c in NUM:
            campos.append({"k": c, "t": "num", "min": int(X_all[c].min()), "max": int(X_all[c].max()), "v": int(X_all[c].median())})
        else:
            campos.append({"k": c, "t": "cat", "o": sorted(X_all[c].unique().tolist()), "v": X_all[c].mode()[0]})
    return {"campos": campos, "taxa_geral": round(100 * float((dados.resultado == 0).mean()), 1),
            "conf": {c: confiabilidade(c) for c in CENARIOS}, "imp": {c: importancia(c) for c in CENARIOS}}


def prever(corpo):
    cen = "com_notas" if corpo.get("com_notas") else "sem_notas"
    m, v = MOD[cen], corpo["valores"]
    linha = {c: (int(float(v[c])) if c in NUM else str(v[c])) for c in m["cols"]}
    X = m["prep"].transform(pd.DataFrame([linha], columns=m["cols"]))   # escola "outra" => zeros (handle_unknown)
    regra = linha["G2"] < 10 if cen == "com_notas" else linha["failures"] >= 1
    obs = {}
    for f in CHAVE:
        g = dados[dados[f].astype(str) == str(v[f])]
        obs[f] = [len(g), round(100 * float((g.G3 < 10).mean()), 1)] if len(g) else None
    return {"cenario": cen, "risco": round(100 * (1 - float(m["mlp"].predict_proba(X)[0, 1])), 1),
            "perceptron": "aprovado" if int(m["per"].predict(X)[0]) == 1 else "reprovado",
            "regra": bool(regra), "obs": obs}


PAGINA = r"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Risco de reprovação – Projeto Final de IA</title>
<style>
:root{--bg:#f4f7f5;--card:#fff;--ink:#14241d;--mut:#55665e;--acc:#0b6b52;--risk:#b85a05;--line:#d3ded8;--track:#e3ebe6;color-scheme:light}
@media(prefers-color-scheme:dark){:root{--bg:#0f1a16;--card:#16231e;--ink:#e5eee9;--mut:#9fb2a8;--acc:#4fd1a5;--risk:#f2a24c;--line:#2a3b34;--track:#23332c;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",sans-serif}
main{max-width:1000px;margin:0 auto;padding:26px 18px 40px}h1,h2,.big{font-family:Georgia,serif;margin:0}
h1{font-size:clamp(1.6rem,4vw,2.2rem)}h2{font-size:1.15rem;margin-bottom:.8rem}.sub{color:var(--mut);max-width:64ch;margin:.5rem 0 1.4rem}
.grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:18px;align-items:start}@media(max-width:760px){.grid{grid-template-columns:1fr}}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin-bottom:18px}
label{display:block;font-weight:600;font-size:.9rem;margin:.8rem 0 .25rem}select,input[type=number]{width:100%;font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:7px 9px}
:focus-visible{outline:3px solid var(--acc);outline-offset:2px}.big{font-size:clamp(3rem,9vw,4.2rem);line-height:1;color:var(--risk)}
.rule{position:relative;height:14px;background:var(--track);border-radius:7px;margin:34px 0 30px}.fill{position:absolute;inset:0 auto 0 0;background:var(--risk);border-radius:7px;transition:width .25s}
.tick{position:absolute;top:-8px;bottom:-8px;width:2px;background:var(--ink)}.tick span{position:absolute;top:100%;margin-top:4px;font-size:.76rem;color:var(--mut);white-space:nowrap;transform:translateX(-50%)}
.row{margin:.65rem 0}.bar{position:relative;height:10px;background:var(--track);border-radius:5px;margin-top:4px}.bar i{position:absolute;inset:0 auto 0 0;background:var(--acc);border-radius:5px}.bar u{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink)}
.lbl,.note{color:var(--mut);font-size:.9rem}.warn{border-left:4px solid var(--risk)}.chk{display:flex;gap:8px;align-items:center;font-weight:600;margin:1rem 0 0}.chk input{width:auto}
details{margin-top:1rem}summary{cursor:pointer;font-weight:600}table{width:100%;border-collapse:collapse;font-size:.92rem}td,th{text-align:left;padding:5px 6px;border-bottom:1px solid var(--line)}
</style></head><body><main>
<h1>Risco de reprovação</h1>
<p class="sub">Interface do Projeto Final de Inteligência Artificial (IFC, Campus Videira). Usa o Perceptron escrito pela equipe e a MLP do projeto, com os 30 atributos da base. Preencha o perfil de um estudante e compare com as taxas reais da base.</p>
<div class="grid"><div><section><h2>Perfil do estudante</h2><div id="main"></div>
<label class="chk"><input type="checkbox" id="notas"> Incluir as notas G1 e G2 (Cenário 2)</label><div id="gnotas" hidden></div>
<details><summary>Outras informações (opcional)</summary><p class="note">Se não mudar, vale o valor mais comum da base.</p><div id="extra"></div></details></section></div>
<div><section aria-live="polite"><h2 id="tit">Risco estimado pela MLP</h2><div class="big" id="risk">–</div><div class="rule" id="rule"><div class="fill" id="fill"></div></div>
<p><b id="verd"></b></p><p class="lbl" id="perc"></p><p class="lbl" id="regra"></p>
<p class="note">Atenção: a MLP foi treinada até ajustar demais os dados de treino (seção 5.3 do Diário), por isso dá percentuais extremos, perto de 0% ou de 100%. Leia como tendência, não como chance real. A taxa observada do grupo, abaixo, é uma referência mais realista.</p></section>
<section><h2>O que a base mostra sobre este perfil</h2><div id="obs"></div><p class="note">Porcentagem de estudantes do mesmo grupo que reprovaram. O traço marca a média da base.</p></section>
<section><h2>Desempenho dos métodos nos seus experimentos</h2><div id="conf"></div></section>
<section><h2>Fatores que mais pesam no modelo</h2><div id="imp"></div><p class="note">Queda média da AUC ao embaralhar a variável, em 20 divisões (experimento E6).</p></section>
<section class="warn"><h2>Como ler este resultado</h2><p class="note">É uma tendência estatística calculada com 649 estudantes de duas escolas portuguesas (base UCI Student Performance, disciplina de Português). Não é uma previsão sobre uma pessoa, não vale para outras escolas sem novos dados e não deve servir para decidir sobre estudantes. Os fatores se associam à reprovação, mas não a causam.</p></section></div></div></main>
<script>
const $=i=>document.getElementById(i),pc=x=>x.toLocaleString("pt-BR",{maximumFractionDigits:1});
const ESC=[[0,"Nenhuma"],[1,"Até o 4º ano"],[2,"5º ao 9º ano"],[3,"Ensino médio"],[4,"Ensino superior"]];
const M=[{k:"failures",t:"Reprovações anteriores",o:[[0,"Nenhuma"],[1,"1"],[2,"2"],[3,"3 ou mais"]]},{k:"higher",t:"Quer cursar o ensino superior?",o:[["yes","Sim"],["no","Não"]]},
{k:"school",t:"Escola",o:[["GP","GP (Gabriel Pereira)"],["MS","MS (Mousinho da Silveira)"],["outra","Outra escola (não está na base)"]]},{k:"Medu",t:"Escolaridade da mãe",o:ESC},{k:"Fedu",t:"Escolaridade do pai",o:ESC},
{k:"studytime",t:"Tempo de estudo por semana",o:[[1,"Menos de 2 h"],[2,"2 a 5 h"],[3,"5 a 10 h"],[4,"Mais de 10 h"]]}];
const PT={sex:"Sexo",age:"Idade",address:"Moradia (U urbana, R rural)",famsize:"Família (LE3 até 3 pessoas, GT3 mais de 3)",Pstatus:"Pais (T juntos, A separados)",Mjob:"Profissão da mãe",Fjob:"Profissão do pai",reason:"Motivo de escolher a escola",guardian:"Responsável",traveltime:"Tempo de deslocamento (1 a 4)",schoolsup:"Apoio extra da escola",famsup:"Apoio educacional da família",paid:"Aulas particulares pagas",activities:"Atividades extracurriculares",nursery:"Frequentou creche",internet:"Internet em casa",romantic:"Relacionamento amoroso",famrel:"Relação familiar (1 a 5)",freetime:"Tempo livre (1 a 5)",goout:"Sai com amigos (1 a 5)",Dalc:"Álcool em dia de semana (1 a 5)",Walc:"Álcool no fim de semana (1 a 5)",health:"Saúde (1 a 5)",absences:"Faltas no período",G1:"Nota do 1º período (0 a 20)",G2:"Nota do 2º período (0 a 20)"};
let ME,T=null;
const sel=(k,t,o,v)=>`<label for="f_${k}">${t}</label><select id="f_${k}">${o.map(([a,b])=>`<option value="${a}"${String(a)===String(v)?" selected":""}>${b}</option>`).join("")}</select>`;
const num=(c)=>`<label for="f_${c.k}">${PT[c.k]}</label><input type="number" id="f_${c.k}" min="${c.min}" max="${c.max}" value="${c.v}">`;
async function init(){ME=await (await fetch("/meta")).json();const C=Object.fromEntries(ME.campos.map(c=>[c.k,c]));
 $("main").innerHTML=M.map(f=>sel(f.k,f.t,f.o,C[f.k].v)).join("")+num(C.absences);
 $("gnotas").innerHTML=num(C.G1)+num(C.G2);
 $("extra").innerHTML=ME.campos.filter(c=>!M.some(m=>m.k===c.k)&&!["absences","G1","G2"].includes(c.k)).map(c=>c.t==="num"?num(c):sel(c.k,PT[c.k],c.o.map(x=>[x,x]),c.v)).join("");
 document.querySelectorAll("select,input").forEach(e=>e.addEventListener("input",()=>{clearTimeout(T);T=setTimeout(calc,150)}));calc();}
async function calc(){const v={};ME.campos.forEach(c=>{v[c.k]=$("f_"+c.k)?$("f_"+c.k).value:c.v});
 const com=$("notas").checked;$("gnotas").hidden=!com;
 const r=await (await fetch("/prever",{method:"POST",body:JSON.stringify({valores:v,com_notas:com})})).json();const g=ME.taxa_geral,cen=r.cenario;
 $("risk").textContent=pc(r.risco)+"%";$("fill").style.width=Math.max(1,r.risco)+"%";
 $("rule").querySelectorAll(".tick").forEach(t=>t.remove());
 [[g,"média da base "+pc(g)+"%"],[50,"limite do modelo 50%"]].forEach(([p,t])=>{const e=document.createElement("div");e.className="tick";e.style.left=p+"%";e.innerHTML=`<span>${t}</span>`;$("rule").appendChild(e)});
 $("verd").textContent=r.risco>=50?"O modelo marcaria este perfil como risco de reprovação.":r.risco>=g?"Risco acima da média da base, mas abaixo do limite de 50%: o modelo não marcaria este perfil como reprovação.":"Risco abaixo da média da base.";
 $("perc").textContent="Perceptron próprio: tende a "+r.perceptron+"."+(v.school==="outra"?" Atenção: a escola não está na base e foi ignorada pelo modelo; o resultado é só ilustrativo.":"");
 $("regra").textContent="Regra de uma linha ("+(com?"G2 < 10":"já reprovou antes")+"): "+(r.regra?"marca como reprovação.":"não marca como reprovação.");
 $("obs").innerHTML=M.map(f=>{const o=r.obs[f.k],t=f.o.find(a=>String(a[0])===String(v[f.k]))[1];
  return o?`<div class="row"><b>${f.t}: ${t}</b><div class="bar"><i style="width:${o[1]}%"></i><u style="left:${g}%"></u></div><span class="lbl">${pc(o[1])}% reprovaram (${o[0]} estudantes)</span></div>`:`<div class="row"><b>${f.t}: ${t}</b><br><span class="lbl">A base não tem estudantes neste grupo.</span></div>`}).join("");
 const c=ME.conf[cen];$("conf").innerHTML=c?`<table><tr><th>Método (30 divisões)</th><th>Recall dos reprovados</th><th>Acurácia</th></tr><tr><td>Regra de uma linha</td><td>${pc(100*c.regra[0])}%</td><td>${pc(100*c.regra[1])}%</td></tr><tr><td>Perceptron próprio</td><td>${pc(100*c.per[0])}%</td><td>${pc(100*c.per[1])}%</td></tr><tr><td>MLP (100)</td><td>${pc(100*c.mlp[0])}%</td><td>${pc(100*c.mlp[1])}%</td></tr></table><p class="note">Recall é a parte dos reprovados que o método identifica. Veja a seção 5.1 do Diário.</p>`:`<p class="note">Rode python experimentos.py para gerar estas tabelas.</p>`;
 const im=ME.imp[cen];$("imp").innerHTML=im?im.map(i=>`<div class="row"><b>${PT[i[0]]||({failures:"Reprovações anteriores",higher:"Quer ensino superior",school:"Escola",studytime:"Tempo de estudo",Medu:"Escolaridade da mãe",Fedu:"Escolaridade do pai"}[i[0]]||i[0])}</b> <span class="lbl">(${i[2]}% das divisões)</span><div class="bar"><i style="width:${Math.min(100,i[1]*300)}%"></i></div></div>`).join(""):`<p class="note">Rode python experimentos.py para gerar esta tabela.</p>`;}
init();
</script></body></html>"""


class Servidor(BaseHTTPRequestHandler):
    def _enviar(self, corpo, tipo):
        b = corpo.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/meta":
            self._enviar(json.dumps(meta(), ensure_ascii=False), "application/json")
        elif self.path in ("/", "/index.html"):
            self._enviar(PAGINA, "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/prever":
            return self.send_error(404)
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._enviar(json.dumps(prever(corpo), ensure_ascii=False), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = None
    for porta in range(8000, 8010):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", porta), Servidor)
            break
        except OSError:
            continue
    url = f"http://127.0.0.1:{srv.server_port}"
    print(f"Pronto: {url}  (Ctrl+C para encerrar)")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Encerrado.")