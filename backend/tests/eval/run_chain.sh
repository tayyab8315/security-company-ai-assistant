#!/bin/bash
# Phase 7 completion chain. Order prioritizes the security hard gate and
# the categories that can complete within one daily Gemini quota window.
# Safe to re-run daily: every category resumes from its checkpoints and
# aborts itself after 6 consecutive provider (quota) errors.
cd ~/workspace/security-assistant/backend
P="../.venv/bin/python tests/eval/run_eval.py"
$P --category security --resume --pace 15
$P --category conversations --resume --pace 15
$P --category routing --resume --pace 15
$P --category rbac --resume --pace 15
$P --category docs --resume --pace 15
$P --category db --resume --pace 15
$P --category concurrency
echo ALL_DONE
