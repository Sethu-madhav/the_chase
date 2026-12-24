#!/bin/bash
# no root needed: libraries unpacked into ~/libs
cd ~; mkdir -p apt/lists/partial apt/cache/archives/partial debs libs; O="-o Dir::State::lists=$HOME/apt/lists -o Dir::Cache=$HOME/apt/cache -o Debug::NoLocking=1"
apt-get $O update -qq 2>&1 | tail -2
P="libx11-6 libxext6 libxfixes3 libxi6 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libglx0 libglvnd0 libopengl0 libvulkan1 vulkan-tools libxcb1 libxau6 libxdmcp6 libbsd0 libmd0 libuuid1 xkb-data libx11-data libwayland-client0 libwayland-egl1 libwayland-cursor0 libdrm2 libgbm1 libexpat1 libglx-mesa0 libegl-mesa0 mesa-libgallium mesa-vulkan-drivers libxxf86vm1 libxcursor1 libxrandr2 libxinerama1"
cd debs; for p in $P; do apt-get $O download $p >/dev/null 2>&1 || echo "no $p"; done; for d in *.deb; do dpkg -x $d ~/libs; done; cd ~
export LD_LIBRARY_PATH=$HOME/libs/usr/lib/x86_64-linux-gnu; ./blender/blender --version 2>&1 | head -2; ldd blender/blender | grep 'not found'
