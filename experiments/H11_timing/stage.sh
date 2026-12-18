set -eu
dest=4090:/root/temp/paper4-h11-yi32
ssh 4090 'mkdir /root/temp/paper4-h11-yi32 && cd /root/temp/paper4-h11-yi32 && mkdir src weights'
rsync -a --exclude=.git --exclude=__pycache__ --exclude=opponents.py ../../H7/q1mat-src/ "$dest/src/"
rsync -a ../../H6/opponents3-pssfix-src/p4/prototypes/kinematic_handoff/opponents.py "$dest/src/p4/prototypes/kinematic_handoff/"
rsync -a ../../H7/latency/weights/{tsmaxcs,mother,mixed,sarl,dsrnn}.zip "$dest/weights/"
rsync -a ../../H6/opponents3-runs-pssfix/pss-s101/policy-2995.zip "$dest/weights/pss.zip"
rsync -a ../../H7/latency/eval-opponent.py bench.py run.sh "$dest/"
