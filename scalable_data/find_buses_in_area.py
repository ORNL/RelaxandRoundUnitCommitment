# West Operating Area (WOA) consists of all facilities west of EASTLI 345 kV (bus
# 38) and west of TRENTO 138kV (bus 24)
# • North Operating Area (NOA) consists of all facilities east of EASTLI 345 kV (bus
# 38) and north of SPORN 345kV (bus 68)
# • South Operating Area (SOA) consists of all facilities east of TRENTO 138kV (bus
# 24) and south of SPORN 345 kV (bus 68)

# Bus 24 is in the SOA
# Bus 38 is in the NOA
# Bus 68 is in SOA

from enum import Enum
import pandas as pd

class Zone(Enum):
    WOA = 1
    NOA = 2
    SOA = 3

# ADDITIONAL INFO

EXTRA_NOA = [63, 38, 33]
EXTRA_SOA = [90, 24, 68]
EXTRA_WOA = []

# Important csvs
combined_limits = "input_data/combined_limits.csv"
op_area = "input_data/op_area.csv"

def given_zones():
    assignments = {}
    df = pd.read_csv(op_area)
    for row in df.itertuples():
        assignments[row.BusNumber] = row.OperatingArea
        
    for x in EXTRA_NOA:
        assignments[x] = 2
        
    for x in EXTRA_SOA:
        assignments[x] = 3
        
    return assignments

def find_connected_indexes(bus_number,df):
    ret = []
    connected_buses = df.loc[df["FromNumber"] == bus_number, 'ToNumber'].tolist()
    connected_buses2 = df.loc[df["ToNumber"] == bus_number, 'FromNumber'].tolist()
    ret.extend(connected_buses)
    ret.extend(connected_buses2)
    return ret
    
    
def format(assignments):
    woa_list = []
    noa_list = []
    soa_list = []
    starting_bus = 0
    ending_bus = 0
    last_zone = 0
    current_zone = 0
    for bus, zone_num in assignments.items():
        current_zone = zone_num
        if current_zone == last_zone:
            ending_bus = bus
            last_zone = current_zone
        else:
            if starting_bus != 0:
                print(f"Zone {assignments[ending_bus]} contains busses {starting_bus} - {ending_bus}")
                starting_bus = bus
                ending_bus = bus
                current_zone = zone_num
                last_zone = zone_num
                
            else:
                starting_bus = bus
                ending_bus = bus
                current_zone = zone_num
                last_zone = zone_num
                
    print(f"Zone {assignments[118]} contains busses {118} - {118}")
            
def main():
    # Begin by creating a lookup table to assign which table is in 1
    
    assignments = given_zones()
    
    df = pd.read_csv(combined_limits)
    for index, row in df.iterrows():
        if row["FromNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["FromNumber"], df)
        empty_list = []
        if len(connections) <= 2:
            continue
        for x in connections:
            if x in assignments:
                empty_list.append(assignments[x])
                
        one_count = empty_list.count(1)
        two_count = empty_list.count(2)
        three_count = empty_list.count(3)
        counts = sorted([one_count, two_count, three_count], reverse=True)
        if counts[0] - counts[1] >= 1 and counts[0] >= 2:
            if counts[0] == one_count:
                assignments[row["FromNumber"]] = 1
            elif counts[0] == two_count:
                assignments[row["FromNumber"]] = 2
                
            elif counts[0] == three_count:
                assignments[row["FromNumber"]] = 3   
    
    for index, row in df.iterrows():
        if row["FromNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["FromNumber"], df)
        empty_list = []
        if len(connections) < 2:
            continue
        for x in connections:
            if x in assignments:
                empty_list.append(assignments[x])
                
        one_count = empty_list.count(1)
        two_count = empty_list.count(2)
        three_count = empty_list.count(3)
        counts = sorted([one_count, two_count, three_count], reverse=True)
        if counts[0] - counts[1] >= 1 and counts[0] >= 2:
            if counts[0] == one_count:
                assignments[row["FromNumber"]] = 1
            elif counts[0] == two_count:
                assignments[row["FromNumber"]] = 2
                
            elif counts[0] == three_count:
                assignments[row["FromNumber"]] = 3
            
    
    for index, row in df.iterrows():
        if row["FromNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["FromNumber"], df)
        empty_list = []
        if len(connections) <= 2:
            continue
        for x in connections:
            if x in assignments:
                empty_list.append(assignments[x])
                
        one_count = empty_list.count(1)
        two_count = empty_list.count(2)
        three_count = empty_list.count(3)
        counts = sorted([one_count, two_count, three_count], reverse=True)
        if counts[0] - counts[1] >= 1 and counts[0] >= 2:
            if counts[0] == one_count:
                assignments[row["FromNumber"]] = 1
            elif counts[0] == two_count:
                assignments[row["FromNumber"]] = 2
                
            elif counts[0] == three_count:
                assignments[row["FromNumber"]] = 3    
    
    for index, row in df.iterrows():
        if row["ToNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["ToNumber"], df)
        try_set = set(connections)
        if len(try_set) == 1:
            if connections[0] in assignments:
                assignments[row["ToNumber"]] = assignments[connections[0]]
                
                
    for index, row in df.iterrows():
        if row["FromNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["FromNumber"], df)
        empty_list = []
        if len(connections) < 2:
            continue
        for x in connections:
            if x in assignments:
                empty_list.append(assignments[x])
        one_count = empty_list.count(1)
        two_count = empty_list.count(2)
        three_count = empty_list.count(3)
        counts = sorted([one_count, two_count, three_count], reverse=True)
        
        if counts[0] - counts[1] >= 1 and counts[0] >= 1:
            if counts[0] == one_count:
                assignments[row["FromNumber"]] = 1
            elif counts[0] == two_count:
                assignments[row["FromNumber"]] = 2
                
            elif counts[0] == three_count:
                assignments[row["FromNumber"]] = 3
            
    
    
    for index, row in df.iterrows():
        if row["FromNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["FromNumber"], df)
        empty_list = []
        if len(connections) < 2:
            continue
        for x in connections:
            if x in assignments:
                empty_list.append(assignments[x])
        one_count = empty_list.count(1)
        two_count = empty_list.count(2)
        three_count = empty_list.count(3)
        counts = sorted([one_count, two_count, three_count], reverse=True)
        
        if counts[0] - counts[1] >= 1 and counts[0] >= 1:
            if counts[0] == one_count:
                assignments[row["FromNumber"]] = 1
            elif counts[0] == two_count:
                assignments[row["FromNumber"]] = 2
                
            elif counts[0] == three_count:
                assignments[row["FromNumber"]] = 3
            
    
    for index, row in df.iterrows():
        if row["ToNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["ToNumber"], df)
        empty_list = []
        if len(connections) < 2:
            continue
        for x in connections:
            if x in assignments:
                empty_list.append(assignments[x])
        one_count = empty_list.count(1)
        two_count = empty_list.count(2)
        three_count = empty_list.count(3)
        counts = sorted([one_count, two_count, three_count], reverse=True)
        
        if counts[0] - counts[1] >= 1 and counts[0] >= 1:
            if counts[0] == one_count:
                assignments[row["ToNumber"]] = 1
            elif counts[0] == two_count:
                assignments[row["ToNumber"]] = 2
                
            elif counts[0] == three_count:
                assignments[row["ToNumber"]] = 3
            
    
    for index, row in df.iterrows():
        if row["ToNumber"] in assignments:
            continue
        connections = find_connected_indexes(row["ToNumber"], df)
        try_set = set(connections)
        if len(try_set) == 1:
            # print("Cool")
            if connections[0] in assignments:
                assignments[row["ToNumber"]] = assignments[connections[0]]
                
    
    
    sorted_dict = dict(sorted(assignments.items()))
    format(sorted_dict)
            
main()