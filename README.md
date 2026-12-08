# fractional-gpu-scheduler

Kubernetes에서 여러 작업이 GPU를 나눠 쓰는 스케줄러의 1차년도 자체점검 코드입니다.
모의 GPU 21대(MIG 56개)에 60초간 평균 7 RPS로 작업을 보내고, RR·SQF·제안 정책의 MIG 예약 점유율(20~50초)과 평균 작업 완료시간(JCT)을 비교합니다. [시험 설정](simulation/configs/selfcheck_7rps.yaml)

Python 3.10 가상환경에서 아래 명령을 실행합니다. `--source`에는 시험 당시의 `config.json`, `manifest.json`, `data/`, `model/`, `evaluation/`이 들어 있는 로컬 폴더를 지정합니다.

```bash
python -m pip install -c simulation/requirements.lock ./simulation
python simulation/report_console.py run --source /path/to/slm_job_types_5x_v1
python simulation/report_console.py occupancy
python simulation/report_console.py jct
```

결과는 `simulation/outputs/selfcheck_7rps/`에 저장됩니다. 재실행할 때는 `run`과 조회 명령 앞에 `--run-dir <새 경로>`를 붙입니다.
합성 입력을 새로 생성하고 SLM을 학습하는 순서는 `python simulation/train_job_types.py --help`에서 확인할 수 있습니다.

라이선스는 [Apache License 2.0](LICENSE)입니다.
