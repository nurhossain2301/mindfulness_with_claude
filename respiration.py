#!/usr/bin/env python
# coding: utf-8

import typing

import numpy as np
import pandas as pd
import json
from scipy.signal import find_peaks
from scipy.signal import resample
from itertools import chain
import matplotlib.pyplot as plt
from scipy import signal


#for peaks and valley and bpm calculation
target_sampling_rate = 10


def sampling_rate(df1):
    t = (df1['time'].to_numpy())/1000 
    xdiff = [t[n]-t[n-1] for n in range(1,len(t))]
    dt = np.mean(xdiff) 
    F = 1 / dt
    
    return F


def resample_data(data, fs):
    x_or, y_or, z_or = [], [], []
    for elememt in data:
        x_or.append(elememt["data"]["x"])
        y_or.append(elememt["data"]["y"])
        z_or.append(elememt["data"]["z"])

    if fs == target_sampling_rate:
        x = x_or
        y = y_or
        z = z_or
    else:
        x = resample(x_or, round(len(x_or)/fs*target_sampling_rate))
        y = resample(y_or, round(len(y_or)/fs*target_sampling_rate))
        z = resample(z_or, round(len(z_or)/fs*target_sampling_rate))

    return x, z


def moving_average(x, w):
    return np.convolve(x, np.ones(w), 'valid') / w


def processing(chunk):
    mean_subed_chunk = chunk-np.mean(chunk)
    moving_avg_chunk = moving_average(mean_subed_chunk, 13)
    processed = (moving_avg_chunk - np.mean(moving_avg_chunk))/np.std(moving_avg_chunk)
    return processed

def process_data(data_, start, end):
    for i, d in enumerate(data_):
        d = processing(d[start:end])
        peaks, _ = find_peaks(d, prominence=0.5)
    return peaks

def get_peaks(z):
    data_ = [z]
    step_size = 60
    final_peaks = []
    for start in range (0, len(data_[0])- step_size*target_sampling_rate, step_size*target_sampling_rate):
        peaks = process_data(data_, start=start, end=start+step_size*target_sampling_rate)
        added_peaks = [start+p for p in peaks]
        final_peaks.append(added_peaks)
    final_peaks = list(chain.from_iterable((final_peaks)))
    return final_peaks


def bpm_calculation(final_valleys, data_len, fs):
    bpm_list = []
    bpm_final = [15]
    for i in range(int(data_len/fs)):
        flag = 0
        for j in range(len(final_valleys)-1):
            if final_valleys[j+1]/fs > i and final_valleys[j+1]/fs <i+1:
                avg_time = min(33, (final_valleys[j+1] - final_valleys[j])/fs)
                bpm_list.append(avg_time)
                flag = 1
                break
        if flag == 1:
    #         print(np.mean(bpm_list))
            bpm_final.append(min(33, np.round(60/np.mean(bpm_list))))
        else: 
            bpm_final.append(bpm_final[-1])
        if len(bpm_list)>5:
            bpm_list.pop(0)

    return bpm_final



def count_breath(data: typing.List[dict]) -> typing.List[typing.Any]:
    print(f"-------count_breath---------")

    ## define phone on flat flag
    flag=False
    print(f"about to run breath count in accelerometer_breath_count data: {data[0:20]}")
    #filter
    fc2 = .05 # Cut-off frequency of the filter
    w2 = fc2 / (10 / 2) # Normalize the frequency
    b2, a2 = signal.butter(2, w2, 'high')

    #for peaks and valley and bpm calculation
    IS_LOCAL = False

    data_len = int(len(data))
    print(f"data_len: {data_len}")

    ind1 = 0
    ind2 = data_len

    df = pd.DataFrame(data)

    fs = round(sampling_rate(df))
    x, z = resample_data(data, fs)
    ##bpm using x axis
    filt_high_x = signal.filtfilt(b2, a2, x)
    final_peaks_x = get_peaks(filt_high_x)
    bpm_final_x = bpm_calculation(final_peaks_x, len(x), target_sampling_rate)
    ##bpm with z axis
    filt_high_z = signal.filtfilt(b2, a2, z)
    final_peaks_z = get_peaks(filt_high_z)
    bpm_final_z = bpm_calculation(final_peaks_z, len(z), target_sampling_rate)

    ##naive merge
    count_x = sum(x_ >= 28 for x_ in bpm_final_x)
    count_z = sum(z_ >= 28 for z_ in bpm_final_z)
    if count_z>count_x:
        bpm_final = bpm_final_x
        final_peaks = final_peaks_x
    else:
        bpm_final = bpm_final_z
        final_peaks = final_peaks_z
    if count_z > 0.5*len(bpm_final) and count_x > 0.5*len(bpm_final):
        flag=True
    vairabilityInRespirationRate = ie_ratio_ibi(final_peaks, target_sampling_rate)
    print(f" bpm_final: {bpm_final}")
    
    #bpm chart smmothing
    fc1 = .2 # Cut-off frequency of the filter
    w1 = fc1 / (10 / 2) # Normalize the frequency
    b1, a1 = signal.butter(2, w1, 'low')
    bpm_smoothed = signal.filtfilt(b1, a1, bpm_final)
    #pass bpm final or bpm_smoothed
    return bpm_smoothed, bpm_final, vairabilityInRespirationRate, flag  # type: ignore


def ie_ratio_ibi(peaks, fs = 10):
    peak_in_second = [x/fs for x in peaks]
    peak_diff = np.diff(peak_in_second)
    ibi = np.std(peak_diff)
    # merged_pv = []
    # min_len = min(len(peaks), len(valleys))
    # for i in range(min_len):
    #     if peaks[0] <valleys[0]:
    #         merged_pv.append(peaks[i])
    #         merged_pv.append(valleys[i])
    #     else:
    #         merged_pv.append(valleys[i])
    #         merged_pv.append(peaks[i])

    return ibi    

def zone_stats(respiration_rate):
    zone_threshold=9
    """
    Args:
        data (list of int): sequence of sensor readings
        threshold (int): the threshold to compare against

    Returns:
        longest_below (int): max consecutive readings < threshold
        total_below   (int): total number of readings < threshold
        above_events  (int): count of transitions into readings > threshold
    """
    longestStreakOfMinutesContinuously = 0
    current_below = 0
    total_below = 0
    numberTimesReenterZoneAfterFirstDropIn = 0
    in_zone = False
    timeToFirstDropInZone = 0
    is_first_drop = False

    for x in respiration_rate:
        # below-threshold tracking

        if x < zone_threshold:
            is_first_drop=True
            current_below += 1
            total_below += 1

        else:
            # break in below-threshold streak
            if not is_first_drop:
                timeToFirstDropInZone+=1
            if current_below > longestStreakOfMinutesContinuously:
                longestStreakOfMinutesContinuously = current_below
            current_below = 0
            # intermittent_events+=1

        # above-threshold event counting: count only on the falling edge
        if x < zone_threshold:
            if not in_zone:
                numberTimesReenterZoneAfterFirstDropIn += 1
            in_zone = True
        else:
            in_zone = False
        # above-threshold event counting: count only on the rising edge


        # above-threshold event counting: count only on the rising edge
    if current_below > longestStreakOfMinutesContinuously:
        longestStreakOfMinutesContinuously = current_below
    if is_first_drop and numberTimesReenterZoneAfterFirstDropIn==0:
        numberTimesReenterZoneAfterFirstDropIn+=1

    average_rr = np.average(respiration_rate)
    baseline_rr = np.average(respiration_rate[:60])
    percentDropFromBaselineToSessionAverage = str(average_rr*100/baseline_rr)+'%'
    avgBreathRate = np.mean(respiration_rate)
    median = np.median(respiration_rate)
    srb = avgBreathRate*np.std(respiration_rate)
    maxBreathRate = np.max(respiration_rate)
    minBreathRate = np.min(respiration_rate)
    standardDev = round(np.std(respiration_rate), 1)
    zoneMinutes = round(total_below/60, 1)
    longestStreakOfMinutesContinuously = round(longestStreakOfMinutesContinuously/60, 1)

    return longestStreakOfMinutesContinuously, numberTimesReenterZoneAfterFirstDropIn, timeToFirstDropInZone, percentDropFromBaselineToSessionAverage, avgBreathRate, median, maxBreathRate, minBreathRate, zoneMinutes, standardDev


# Example usage:
if __name__ == "__main__":
    readings = [0.2, 0.5, 0.3, 0.8, 1.1, 0.9, 0.4, 0.3, 1.2, 1.3, 0.7]
    thresh   = 0.7

    longest_run, total_count, rises = threshold_analysis(readings, thresh)
    print(f"Longest consecutive below  {thresh}: {longest_run}")
    print(f"Total   readings below     {thresh}: {total_count}")
    print(f"Times reading rose above {thresh}: {rises}")