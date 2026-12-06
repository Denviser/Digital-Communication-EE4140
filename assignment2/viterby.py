"""
Viterbi Algorithm for MLSE in ISI Channels
4-PAM Modulation with L=3 Channel Taps
"""

import numpy as np
import matplotlib.pyplot as plt
from itertools import product
from typing import Tuple, Dict


# =============================================================================
# CLASS DEFINITIONS
# =============================================================================

class ISIChannel:
    """ISI Channel with L-tap impulse response"""
    
    def __init__(self, taps: np.ndarray):
        self.taps = np.array(taps)
        self.L = len(taps)
    
    def apply(self, symbols: np.ndarray, noise_std: float = 0.0) -> np.ndarray:
        """Apply channel: r(k) = Σ f_l * I(k-l) + v(k)"""
        N = len(symbols)
        received = np.zeros(N)
        
        for l in range(self.L):
            if l == 0:
                received += self.taps[l] * symbols
            else:
                received[l:] += self.taps[l] * symbols[:-l]
        
        if noise_std > 0:
            received += np.random.randn(N) * noise_std
        
        return received


class PAMModulator:
    """M-ary PAM with normalized power"""
    
    def __init__(self, M: int = 4):
        self.M = M
        self.constellation = np.arange(-(M-1), M, 2, dtype=float)
        
        # Normalize: E[|I(k)|²] = 1
        power = np.mean(self.constellation**2)
        self.constellation /= np.sqrt(power)
    
    def generate_symbols(self, N: int) -> np.ndarray:
        return np.random.choice(self.constellation, size=N)


class ViterbiMLSE:
    """Viterbi MLSE Detector for ISI Channels"""
    
    def __init__(self, channel_taps: np.ndarray, constellation: np.ndarray, delta: int):
        self.taps = np.array(channel_taps)
        self.L = len(channel_taps)
        self.constellation = np.array(constellation)
        self.M = len(constellation)
        self.delta = delta
        
        # Build state space: (L-1) previous symbols
        if self.L > 1:
            self.states = list(product(constellation, repeat=self.L-1))
        else:
            self.states = [()]
        
        self.num_states = len(self.states)
        self.state_to_idx = {state: idx for idx, state in enumerate(self.states)}
        self._build_trellis()
    
    def _build_trellis(self):
        """Precompute state transitions"""
        self.transitions = {}
        
        for from_idx, from_state in enumerate(self.states):
            trans_list = []
            
            for input_symbol in self.constellation:
                # Next state: shift in new symbol, drop oldest
                if self.L == 1:
                    to_state = ()
                else:
                    to_state = tuple([input_symbol] + list(from_state[:-1]))
                
                to_idx = self.state_to_idx[to_state]
                
                # Expected output: r(k) = f0*I(k) + f1*I(k-1) + ...
                symbols = [input_symbol] + list(from_state)
                expected_output = np.dot(self.taps, symbols[:self.L])
                
                trans_list.append((to_idx, input_symbol, expected_output))
            
            self.transitions[from_idx] = trans_list
    
    def detect(self, received: np.ndarray) -> np.ndarray:
        """Viterbi detection with trace-back"""
        N = len(received)
        
        # Initialize metrics
        path_metrics = np.full(self.num_states, np.inf)
        path_metrics[0] = 0  # Start from zero state
        
        # Survivor paths
        paths = {i: [] for i in range(self.num_states)}
        detected = []
        
        # Forward pass
        for k in range(N):
            new_metrics = np.full(self.num_states, np.inf)
            new_paths = {}
            
            for from_idx in range(self.num_states):
                for (to_idx, symbol, expected) in self.transitions[from_idx]:
                    # Branch metric: squared error
                    branch_metric = (received[k] - expected)**2
                    metric = path_metrics[from_idx] + branch_metric
                    
                    if metric < new_metrics[to_idx]:
                        new_metrics[to_idx] = metric
                        new_paths[to_idx] = paths[from_idx] + [symbol]
            
            path_metrics = new_metrics
            paths = new_paths
            
            # Trace-back decision
            if k >= self.delta:
                best_state = np.argmin(path_metrics)
                if len(paths[best_state]) > self.delta:
                    detected.append(paths[best_state][0])
                    
                    # Truncate paths
                    for state in range(self.num_states):
                        if len(paths[state]) > self.delta:
                            paths[state] = paths[state][1:]
        
        # Final trace-back
        best_state = np.argmin(path_metrics)
        detected.extend(paths[best_state])
        
        return np.array(detected)

class ViterbiDDFSE:
    def __init__(self, all_channel_taps: np.ndarray, constellation: np.ndarray, delta: int,truncation_num_taps:int):
        self.taps = np.array(all_channel_taps[:truncation_num_taps])
        self.total_num_taps=len(all_channel_taps)
        self.remaining_taps=np.array(all_channel_taps[truncation_num_taps:])
        #print("remaining is",self.taps)
        self.L = truncation_num_taps
        self.constellation = np.array(constellation)
        self.M = len(constellation)
        self.delta = delta
        
        # Build state space: (L-1) previous symbols
        if self.L > 1:
            self.states = list(product(constellation, repeat=self.L-1))
        else:
            self.states = [()]
        
        #self.dfse_states=[[constellation[0] for i in range(len(self.remaining_taps))] for j in range(len(self.states))]
        self.num_states = len(self.states)
        self.state_to_idx = {state: idx for idx, state in enumerate(self.states)}
        self._build_trellis()
    
    def _build_trellis(self):
        """Precompute state transitions"""
        self.transitions = {}
        
        for from_idx, from_state in enumerate(self.states):
            trans_list = []
            
            for input_symbol in self.constellation:
                # Next state: shift in new symbol, drop oldest
                if self.L == 1:
                    to_state = ()
                else:
                    to_state = tuple([input_symbol] + list(from_state[:-1]))
                
                to_idx = self.state_to_idx[to_state]
                
                # Expected output: r(k) = f0*I(k) + f1*I(k-1) + ...
                symbols = [input_symbol] + list(from_state)
                expected_output = np.dot(self.taps, symbols[:self.L])
                
                trans_list.append((to_idx, input_symbol, expected_output))
            
            self.transitions[from_idx] = trans_list
    
    def add_dfse_part(self,paths,from_ind):
        if len(paths[from_ind])<self.total_num_taps:
            return 0
        else:
            return np.dot(self.remaining_taps,paths[from_ind][-self.L:-self.L-len(self.remaining_taps):-1])

    def detect(self, received: np.ndarray) -> np.ndarray:
        """Viterbi detection with trace-back"""
        N = len(received)
        
        # Initialize metrics
        path_metrics = np.full(self.num_states, 1e6)
        path_metrics[0] = 0  # Start from zero state
        
        # Survivor paths
        paths = {i: [] for i in range(self.num_states)}
        detected = []
        detected = []
        
        # Forward pass
        for k in range(N):
            new_metrics = np.full(self.num_states, np.inf)
            new_paths = {}
            
            for from_idx in range(self.num_states):
                for (to_idx, symbol, expected) in self.transitions[from_idx]:
                    # Branch metric and using decision feedback
                    #print("pahts is",paths)
                    branch_metric = (received[k] - (expected+self.add_dfse_part(paths,from_idx)))**2
                    metric = path_metrics[from_idx] + branch_metric
                    
                    if metric < new_metrics[to_idx]:
                        #print("to idx",to_idx)
                        new_metrics[to_idx] = metric
                        new_paths[to_idx] = paths[from_idx] + [symbol]
            
            # for ind in paths:
            #     if ind not in new_paths:
            #         new_paths[ind]=paths[ind]
            
            
            path_metrics = new_metrics
            paths = new_paths
            # Trace-back decision
            if k >= self.delta:
                best_state = np.argmin(path_metrics)
                if len(paths[best_state]) > self.delta:
                    detected.append(paths[best_state][0])
                    
                    # Truncate paths
                    for state in range(self.num_states):
                        if len(paths[state]) > self.delta:
                            paths[state] = paths[state][1:]
        
        # Final trace-back
        best_state = np.argmin(path_metrics)
        detected.extend(paths[best_state])
        
        #print("detected is",detected)
        return np.array(detected)


# =============================================================================
# SIMULATION FUNCTIONS
# =============================================================================

def compute_ser(transmitted: np.ndarray, detected: np.ndarray) -> float:

    """Calculate Symbol Error Rate"""
    min_len = min(len(transmitted), len(detected))
    #print("Length of transmitted and detected:", len(transmitted), len(detected))
    errors = np.sum(transmitted[:min_len] != detected[:min_len])
    return errors / min_len


def run_simulation(delta: int, snr_db_range: np.ndarray, 
                   num_symbols: int = 100000, num_tail: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Run simulation for given trace-back depth"""
    
    # Channel: F(z) = (1/√2)(0.8 - z^{-1} + 0.6z^{-2})
    channel_taps = np.array([0.8, -1.0, 0.6]) / np.sqrt(2)
    
    modulator = PAMModulator(M=4)
    channel = ISIChannel(channel_taps)
    
    ser_results = []
    
    print(f"\n{'='*60}")
    print(f"Running: δ = {delta}")
    print(f"{'='*60}")
    print(f"{'SNR (dB)':>10} | {'SER':>12} | {'log10(SER)':>12}")
    print(f"{'-'*60}")
    
    for snr_db in snr_db_range:
        # Noise variance: SNR = 1/σ_v²
        snr_linear = 10**(snr_db / 10)
        sigma_v = np.sqrt(1.0 / snr_linear)
        
        # Generate symbols + tail
        symbols = modulator.generate_symbols(num_symbols + num_tail)
        symbols[-num_tail:] = modulator.constellation[len(modulator.constellation)//2]
        
        # Channel + noise
        received = channel.apply(symbols, noise_std=sigma_v)
        
        # Viterbi detection
        detector = ViterbiMLSE(channel_taps, modulator.constellation, delta)
        detected = detector.detect(received)
        
        # Compute SER (exclude tail)
        ser = compute_ser(symbols[:num_symbols], detected[:num_symbols])
        ser_results.append(ser)
        
        log_ser = np.log10(ser) if ser > 0 else -10
        print(f"{snr_db:10.0f} | {ser:12.6e} | {log_ser:12.3f}")
    
    return snr_db_range, np.array(ser_results)


def plot_results(results_dict: Dict[int, Dict]):
    """Plot log10(SER) vs 10log10(SNR)"""
    plt.figure(figsize=(10, 7))
    
    for delta in sorted(results_dict.keys()):
        snr_db = results_dict[delta]['snr_db']
        ser = results_dict[delta]['ser']
        log_ser = np.log10(np.maximum(ser, 1e-10))
        
        plt.plot(snr_db, log_ser, marker='o', linewidth=2, 
                markersize=8, label=f'δ = {delta}')
    
    plt.xlabel('10 log₁₀(SNR) [dB]', fontsize=13, fontweight='bold')
    plt.ylabel('log₁₀(SER)', fontsize=13, fontweight='bold')
    plt.title('Viterbi MLSE for ISI Channel (4-PAM, L=3)', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    plt.savefig('fig1_viterbi_mlse.png', dpi=300, bbox_inches='tight')
    print(f"\nPlot saved as: fig1_viterbi_mlse.png")
    plt.show()



# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main simulation"""
    # Parameters
    SNR_DB_RANGE = np.arange(0, 18, 2)  # 0 to 16 dB in 2dB steps
    DELTA_VALUES = [5, 10, 20, 60]
    NUM_SYMBOLS = 100000
    NUM_TAIL = 2
    

    np.random.seed(42)
    
    #test()
    print("\n" + "="*60)
    print("VITERBI MLSE SIMULATION")
    print("4-PAM, L=3, 100,000 symbols")
    print("="*60)
    
    # Run for all delta values
    results = {}
    for delta in DELTA_VALUES:
        snr_db, ser = run_simulation(delta, SNR_DB_RANGE, NUM_SYMBOLS, NUM_TAIL)
        results[delta] = {'snr_db': snr_db, 'ser': ser}
    
    # Plot
    plot_results(results)
    
    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)

def run_simulation_fig_2(channel_taps:np.ndarray,snr_db_range: np.ndarray,delta: int=30, 
                   num_symbols: int = 100000, num_tail: int = 2,truncation:bool=False,DFSE:bool=False) -> Tuple[np.ndarray, np.ndarray]:
    """Run simulation for given trace-back depth"""
    
    # Channel: F(z) = (1/√2)(0.8 - z^{-1} + 0.6z^{-2})
    
    modulator = PAMModulator(M=2)
    channel = ISIChannel(channel_taps)
    
    ser_results = []
    
    print(f"\n{'='*60}")
    print(f"Running: δ = {delta}")
    print(f"{'='*60}")
    print(f"{'SNR (dB)':>10} | {'SER':>12} | {'log10(SER)':>12}")
    print(f"{'-'*60}")
    
    for snr_db in snr_db_range:
        # Noise variance: SNR = 1/σ_v²
        snr_linear = 10**(snr_db / 10)
        sigma_v = np.sqrt(1.0 / snr_linear)
        
        # Generate symbols + tail
        symbols = modulator.generate_symbols(num_symbols + num_tail)
        symbols[-num_tail:] = modulator.constellation[len(modulator.constellation)//2]
        
        # Channel + noise
        received = channel.apply(symbols, noise_std=sigma_v)
        
        # Viterbi detection
        if truncation:
            detector = ViterbiMLSE(channel_taps[:3], modulator.constellation, delta)
            detected = detector.detect(received)
        
        elif DFSE:
            detector = ViterbiDDFSE(channel_taps, modulator.constellation, delta,truncation_num_taps=3)
            detected = detector.detect(received)
        else:
            detector = ViterbiMLSE(channel_taps, modulator.constellation, delta)
            detected = detector.detect(received)
            
        # Compute SER (exclude tail)
        ser = compute_ser(symbols[:num_symbols], detected[:num_symbols])
        ser_results.append(ser)
        
        log_ser = np.log10(ser) if ser > 0 else -10
        print(f"{snr_db:10.0f} | {ser:12.6e} | {log_ser:12.3f}")
    
    return snr_db_range, np.array(ser_results)



def run_fig_2_and_plot():
    SNR_DB_RANGE = np.arange(0, 21, 4)  # 0 to 16 dB in 2dB steps
    DELTA= 30
    NUM_SYMBOLS = 100000
    NUM_TAIL = 4
    

    # np.random.seed(42)
    

    channel_taps_full = np.array([1, -0.95, 0.5,0.15,-0.2,-0.1])
    C=np.linalg.norm(channel_taps_full)
    print("C=",C)
    channel_taps_full = channel_taps_full / C

    #test()
    print("\n" + "="*60)
    print("VITERBI MLSE SIMULATION")
    print("2-PAM, L=6, 100,000 symbols")
    print("="*60)
    
    # Run for all delta values
    results = {}
    
    snr_db, ser = run_simulation_fig_2(channel_taps=channel_taps_full,snr_db_range=SNR_DB_RANGE,delta=DELTA,num_symbols=NUM_SYMBOLS, num_tail=NUM_TAIL)
    results["full"] = {'snr_db': snr_db, 'ser': ser}

    snr_db, ser = run_simulation_fig_2(channel_taps=channel_taps_full,snr_db_range=SNR_DB_RANGE,delta=DELTA,num_symbols=NUM_SYMBOLS, num_tail=NUM_TAIL,truncation=True)
    results["truncated"] = {'snr_db': snr_db, 'ser': ser}

    snr_db, ser = run_simulation_fig_2(channel_taps=channel_taps_full,snr_db_range=SNR_DB_RANGE,delta=DELTA,num_symbols=NUM_SYMBOLS, num_tail=NUM_TAIL,DFSE=True)
    results["DDFSE"] = {'snr_db': snr_db, 'ser': ser}
    # Plot
    
    #np.save('viterbi.npy',results['full']['ser'])

    plt.plot(results["full"]['snr_db'], np.log10(np.maximum(results["full"]['ser'],1e-10)), marker='o', linewidth=2, 
                markersize=8, label="full")
    plt.plot(results["truncated"]['snr_db'], np.log10(np.maximum(results["truncated"]['ser'],1e-10)), marker='o', linewidth=2, 
                markersize=8, label="truncated")
    plt.plot(results["DDFSE"]['snr_db'], np.log10(np.maximum(results["DDFSE"]['ser'],1e-10)), marker='o', linewidth=2, 
                markersize=8, label="DDFSE")

    plt.xlabel('10 log₁₀(SNR) [dB]', fontsize=13, fontweight='bold')
    plt.ylabel('log₁₀(SER)', fontsize=13, fontweight='bold')
    plt.title('Viterbi MLSE for ISI Channel (2-PAM, L=6) for delta=30', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    
    plt.savefig('fig2_viterbi_mlse.png', dpi=300, bbox_inches='tight')
    #plt.savefig('fig1_viterbi_mlse.png', dpi=300, bbox_inches='tight')
    #print(f"\nPlot saved as: fig1_viterbi_mlse.png")
    plt.show()

    

    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()
    run_fig_2_and_plot()
