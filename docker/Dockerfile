FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
    gawk wget git diffstat unzip texinfo gcc build-essential chrpath socat \
    cpio python3 python3-pip python3-pexpect xz-utils debianutils iputils-ping \
    python3-git python3-jinja2 python3-yaml libegl1-mesa libsdl1.2-dev \
    python3-subunit mesa-common-dev zstd liblz4-tool file locales curl \
    tmux patch bzip2 rsync bc device-tree-compiler tcl ca-certificates \
    sudo libtinfo5 libncurses5 \
    && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US.UTF-8

# Install current Google repo launcher (as recommended by Xilinx/yocto-manifests)
RUN curl -fsSL https://storage.googleapis.com/git-repo-downloads/repo -o /usr/local/bin/repo \
    && chmod a+x /usr/local/bin/repo

# Match host user UID/GID so bind-mounted files stay owned by akshay
ARG UID=1000
ARG GID=1000
ARG USER=akshay
RUN groupadd -g ${GID} ${USER} \
    && useradd -m -u ${UID} -g ${GID} -s /bin/bash ${USER} \
    && echo "${USER} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

# Yocto requires bash as /bin/sh (Ubuntu defaults to dash)
RUN ln -sf /bin/bash /bin/sh

USER ${USER}
WORKDIR /home/${USER}
ENV SHELL=/bin/bash
