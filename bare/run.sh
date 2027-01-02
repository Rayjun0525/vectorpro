#!/bin/sh
# Learns the programs, starts virtual machines that contain nothing else, and checks what they did.
# Needs qemu-system-x86_64 and: rustup target add x86_64-unknown-none
set -eu
cd "$(dirname "$0")"
(cd .. && cargo build --release --bin tp)
tp=../target/release/tp
for n in add double half odd; do $tp learn ../lessons/$n.json -o lessons/$n.tp; done
$tp learn ../lessons/multiply.json -o lessons/multiply.tp --use lessons/add.tp --use lessons/double.tp --use lessons/half.tp --use lessons/odd.tp
for n in bit_0 bit_3 bit_7 set_bit_0 clear_bit_0 set_bit_3 clear_bit_3 times_8 same \
    serial_put clock_read fpu_off fpu_on screen_put reset \
    wait_key signals_on timer_start on_timer on_key next_turn lock_memory unlock_memory \
    disk_read disk_write disk_get disk_put disk_finish; do $tp learn lessons/$n.json -o lessons/$n.tp; done
cargo build --release

# start KERNEL OUTPUT [more]: -no-reboot ends the machine when its CPU is reset.
start() {
    kernel=$1 out=$2; shift 2; rm -f "$out"
    timeout 60 qemu-system-x86_64 -kernel target/x86_64-unknown-none/release/$kernel -m 256 -display none -serial file:"$out" -no-reboot "$@"
}
# Presses a key whenever the output asks for one.
press() {
    for text in "1. Waiting" "2. Signals"; do
        tries=0
        until grep -q "$text" "$1" 2>/dev/null; do sleep 0.1; tries=$((tries + 1)); [ $tries -lt 300 ] || return 0; done
        sleep 0.5
        echo "sendkey a"
    done
    sleep 5
}

start bare target/bare.txt -rtc base=2031-05-06T07:08:09
diff target/bare.txt expected/bare.txt

disk=target/disk.img
rm -f $disk; truncate -s 1M $disk
for n in 1 2; do
    rm -f target/tasks$n.txt
    press target/tasks$n.txt | start tasks target/tasks$n.txt -monitor stdio -drive file=$disk,format=raw,if=ide > /dev/null
    diff target/tasks$n.txt expected/tasks$n.txt
done
cat target/bare.txt target/tasks2.txt
echo "As expected."
