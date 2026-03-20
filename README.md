# PPO Implementation for Continuous Control

A from-scratch PyTorch implementation of Proximal Policy Optimisation (PPO), tested and working on continuous control environments such as LunarLander-v3 Continuous. Supports both feedforward and recurrent (GRU-based) policy and value networks.

## Project Description

This repository contains a clean PPO implementation built from scratch following the original OpenAI paper (see https://arxiv.org/pdf/1707.06347). The implementation supports both standard feedforward networks and GRU-based recurrent networks, making it applicable to both fully observable and partially observable environments. The recurrent variant uses Truncated Backpropagation Through Time (TBPTT) during network updates. Both continuous (Box) and discrete (Discrete) action spaces are supported across all network variants.

## Getting Started

To run the code in this repository, the following requirements must be met

- Use Python 3.12, other Python versions remain untested and we cannot guarantee that they are compatible
- Install a compatible cuda version if you want to use Nvidia GPUs for training
- Get a compatible torch for your system. Code is generally agnostic to the device you use (default is cpu), we tested exclusively with cuda 12.1 and the corresponding compatible torch distribution
- Install the following packages:
    - Box2D (pip install Box2D) - necessary for lunar lander continuous environment testing
    - gymnasium (pip install gymnasium) - required generally for any gym environment
    - wandb (pip install wandb) - required if one wants to log any metrics to W&B. The scripts are generally agnostic to this, a flag is set if one wants to log to W&B and the W&B project and run descriptions are explicitly defined in the training and testing scripts. Before starting a training or testing run, one must first login to W&B to ensure that the script does not throw an error

## Repository Structure

This repository consists of the following directories and scripts

### PPO

This is the heart of the implementation. PolicyNetwork and ValueNetwork define multiple kinds of networks (Feedforward, GRU) that can be used for different settings. They were implemented with methods according to what is needed for PPO. PPO is a from-scratch implementation of the Proximal Policy Optimisation algorithm originally published by OpenAI (see https://arxiv.org/pdf/1707.06347). utils and eval_utils are utility functions used to facilitate operations and evaluation of trained policies.

### Models and Model Testing Scripts

This directory contains example models trained using both vanilla PPO and RNN PPO along with their respective testing scripts. Fully trained lunar lander corresponds to normal feedforward PPO training (model_testing.py), and GRU lunar lander solved corresponds to RNN PPO training (rnn_model_testing.py).

### Model Training Scripts

PPO_train and PPO_rnn_train are the training scripts for the feedforward and GRU versions of the policy and value networks respectively, both demonstrated on the LunarLander-v3 Continuous environment.

## Different Branches

The main branch contains the latest working code. Besides this, the following branches exist:

### POMDP Lunar Lander

This branch's purpose was to test the RNN policy and value function implementations. A POMDP Lunar Lander environment was artificially created by removing the velocity measurements from the Lunar Lander observations and normal feedforward against GRU-based policies were tested. The result was a failing feedforward policy, but a GRU that can deduce the velocity of the lander from its memory of past positions, managing to solve the environment and proving the correct functionality of the network implementations.
