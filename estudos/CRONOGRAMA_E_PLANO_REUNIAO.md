# 📚 Branch de Estudos & Cronograma Oficial do TCC (Dez/2026 – Jun/2027)

Branch dedicada aos estudos técnicos da IA (YOLO, métricas, validação cruzada), animações 3D explicativas e planejamento de entregas para alinhamento com o orientador (**Prof. João Paulo de Melo**).

---

## 🗓️ Cronograma Realista do TCC (Dezembro/2026 a Junho/2027)

| Período | Fase Principal | Entregas Concretas |
| :--- | :--- | :--- |
| **Dez/2026 (Semanas 2–3)** | **Teoria da IA (Sem treinar ainda)** | Concluir a base teórica (Issues #2 a #5): funcionamento do YOLOv8, leitura dos gráficos (`Loss`, `Precisão`, `Recall`, `mAP`, Matriz de Confusão), `Data Leakage` e `5-Fold Cross-Validation`. |
| **Dez/2026 (Semana 4)** | **Dia de Revisão Documental do TCC + CEP** | Ajustar o documento do TCC (remover placeholders do modelo, atualizar metodologia para os 3 bancos aprovados, citar Guia de IA Inaep 2026) e acompanhar a submissão na Plataforma Brasil. |
| **Jan/2027 (Semanas 1–3)** | **Execução dos Treinamentos Finais da IA** | Rodar o **Treino 03** (`5-Fold` por paciente com os 3 bancos) + comparar tamanhos de arquitetura (`YOLOv8n` vs `YOLOv8s` vs `YOLOv8m`) e consolidar o modelo final (`best.pt`). |
| **Jan/2027 (Semana 4)** | **Exportação & Prova de Conceito da Integração** | Exportar o modelo validado (`.tflite` e/ou `best.pt` via API Python) e testar a primeira chamada real retornando a detecção em imagem de teste. |
| **Fev/2027** | **Integração IA + App Mobile** | Conectar o **front-end mobile (já iniciado)** com a IA (via API Python ou `.tflite`) — eliminando logo o maior risco técnico do projeto. |
| **Mar/2027** | **Aplicação Web/Desktop + Banco de Dados** | Desenvolver a interface Web/Desktop e integrar o banco de dados (login, cadastro de paciente fictício, histórico e geração de relatório de probabilidade). |
| **Abr/2027** | **Validação Ponta a Ponta do Sistema** | Testes completos de integração, desempenho, tempo de resposta e validação visual das detecções (usando exclusivamente dados fictícios/simulados no sistema). |
| **Mai/2027** | **Redação Final do TCC e Revisão ABNT** | Escrever os capítulos de Camada de Negócio, Camada de Apresentação, Resultados e Conclusão; revisão completa nas normas ABNT. |
| **Jun/2027** | **Preparação e Defesa na Banca** | Montar slides finais (incluindo as animações 3D desta branch), ensaiar a apresentação e defender o TCC. |

---

## 🎬 Conteúdo desta Branch (`estudos`)
* [`animacoes/animacao_threejs_tcc.html`](animacoes/animacao_threejs_tcc.html) — Animação 3D interativa em **Three.js** comparando o Treino 02 (3 bancos + 1 sorteio) com o Treino 03 (`5-Fold` + Votação Ensemble).
* [`animacoes/animacao_treino_3d.html`](animacoes/animacao_treino_3d.html) — Versão 3D offline leve (sem depender de internet/CDN).
* [`exemplos_codigo/train_lidc_5fold_por_paciente.py`](exemplos_codigo/train_lidc_5fold_por_paciente.py) — Código estruturado do Treino 03 (`5-Fold` por paciente + função de votação).
