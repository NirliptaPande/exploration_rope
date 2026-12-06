bash setup.sh
export HF_HOME=/workspace/hf_cache
tmux new -s rope

# # E0: paste both logs back to me before running anything else
# python run_e0.py --model flux2 | tee results/e0_flux2.log
# python run_e0.py --model flux3 | tee results/e0_flux3.log

# # Smoke test of E1/E2 (a few minutes), then plot
# python run_e12.py --model flux3 --n-prompts 2 --seeds 0 --steps 20 --log-every 5 --tag _smoke
# python plot_e12.py results/e12_flux3_1024_smoke.pt plots_smoke

# Full runs (set --call-index / --batch-index from the E0 call log first)
python run_e12.py --model flux2
python run_e12.py --model flux3
python plot_e12.py results/e12_flux2_1024.pt plots_flux2 | tee plots_flux2/summary.txt
python plot_e12.py results/e12_flux3_1024.pt plots_flux3 | tee plots_flux3/summary.txt

#runs on additional experiments
python e1_mass.py   results/e12_flux3_1024.pt plots_flux3
python e2_diff.py   results/e12_flux3_1024.pt plots_flux3
python text_mass.py results/e12_flux3_1024.pt plots_flux3
python p2_check.py  results/e12_flux3_1024.pt