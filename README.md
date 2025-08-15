# AIG-Recipe Model

This repository contains the implementation of a **Graph Neural Network (GNN)** model for processing **And-Inverter Graphs (AIGs)** together with **logic synthesis recipes** to predict key circuit metrics such as **delay** and **area**.

---

## 📌 Overview

The AIG-Recipe Model integrates structural information from AIG circuit graphs and optimization patterns from synthesis recipes to learn accurate predictions of circuit performance.  
This is useful for tasks like **EDA optimization**, **design space exploration**, and **rapid synthesis evaluation** without running full physical synthesis.

---

## 🏗 Architecture

The model consists of two main processing paths:

1. **AIG Processing Path**
   - Reads `.bench` files containing AIG netlists.
   - Converts them into graph structures (`nodes` as gates, `edges` as connections).
   - Uses **node embedding networks** followed by **self-attention layers** to learn rich structural representations.

2. **Recipe Processing Path**
   - Encodes synthesis recipes (sequence of commands) using fully connected layers.
   - Generates **recipe embeddings** capturing optimization behavior.

The two embeddings are combined and fed into **graph-based regression layers** to predict:
- **Delay**
- **Area**
- **QOR**

---

## 📦 Installation

# Clone the repository
git clone 