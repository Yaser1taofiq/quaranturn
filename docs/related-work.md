# Related work

What this is about has been described by others, under several names:

- Zhang et al., [How Language Model Hallucinations Can Snowball](https://arxiv.org/abs/2305.13534): a model that has committed to a wrong answer goes on to justify it with claims that it recognises as false when it is asked about them separately.
- Laban et al., [LLMs Get Lost In Multi-Turn Conversation](https://arxiv.org/abs/2505.06120): the same task, spread over several turns instead of one, costs 39% on average. One of the reasons is that models rely on their own earlier, premature answers.
- Drew Breunig, [How Long Contexts Fail](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html): calls it context poisoning when a hallucination gets into the context and is then referred to again and again.
- OWASP, [ASI06: Memory & Context Poisoning](https://genai.owasp.org/agentic-applications-2026/asi06-memory-context-poisoning/): the same effect, caused on purpose by an attacker.

Finding contradictions in conversations:

- Nie et al., [I like fish, especially dolphins](https://aclanthology.org/2021.acl-long.134/): the DECODE dataset, with classifiers trained to find contradictions in dialogues.
- Mündler et al., [Self-contradictory Hallucinations of Large Language Models](https://arxiv.org/abs/2305.15852): lets a model find and remove contradictions within its own text.

Keeping track of why something is believed, and taking back what was built on it, is an old idea: Jon Doyle, [A Truth Maintenance System](https://doi.org/10.1016/0004-3702(79)90008-0) (1979), and Johan de Kleer, [An Assumption-based TMS](https://doi.org/10.1016/0004-3702(86)90080-9) (1986).

## Similar projects

- [SHAMA](https://github.com/gowthamsai09/shama) and [Veritas](https://github.com/Iam-Raghava/veritas) are memory libraries that resolve contradictions between stored facts.
- [Corollary](https://github.com/gabe-santana/corollary) is an agent runtime built on beliefs and their justifications.
- [TruthGuard](https://github.com/spyrae/truthguard) hooks into coding agents and checks whether their tool calls did what the agent says they did.

They have to be built into an agent. Quaranturn works on the plain message history, so it fits in front of programs that know nothing about it.
