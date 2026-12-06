source /home/victorvictor/noise-env/bin/activate
export YOLO_AUTOINSTALL=false
cd /home/victorvictor/Traffic_Noise_Monitor
python3 -m noise_monitor.main --mode collect --notes upload 2>&1 | tee -i -a /home/victorvictor/Traffic_Noise_Monitor/data/logs/run_20261201_164124.log
