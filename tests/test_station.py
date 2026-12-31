import unittest
from simulation.station import Station, Vehicle, load_inputs, generate_vehicles, simulate, replication_seed
from random_generator.lcg import LCG

def v(i,t=0.,fuel='gasoline',payment='cashier'):
    return Vehicle(i,t,fuel,payment,10.,2.,5.,3.,4.,2. if payment=='cashier' else 0.,1.)

class StationTests(unittest.TestCase):
    def setUp(self):
        self.c,self.p=load_inputs()
        self.c.update(duration_seconds=100,gasoline_positions=1,lpg_positions=1,attendants=1,cashiers=1)
    def test_single_vehicle_hand_calculation(self):
        rows,m,_=Station(self.c).run([v(1)])
        r=rows[0]
        self.assertEqual((r['pump_entry'],r['flow_start'],r['flow_end'],r['finish_end'],r['payment_start'],r['payment_end'],r['exit']),(0,2,7,10,11,15,17))
        self.assertEqual(r['total_wait'],0)
        self.assertAlmostEqual(m['gasoline_pump_utilization'],.17)
        self.assertAlmostEqual(m['attendant_utilization'],.05)
        self.assertAlmostEqual(m['cashier_utilization'],.04)
    def test_pump_fifo(self):
        rows,m,_=Station(self.c).run([v(1),v(2,1)])
        self.assertEqual(rows[1]['pump_entry'],17)
        self.assertEqual(rows[1]['pump_wait'],16)
        self.assertEqual(m['gasoline_pump_max_queue'],1)
        self.assertAlmostEqual(m['gasoline_pump_mean_queue'],.16)
    def test_lpg_attendant_held(self):
        _,m,_=Station(self.c).run([v(1,fuel='lpg')])
        self.assertAlmostEqual(m['attendant_utilization'],.10)
    def test_finish_must_wait_for_attendant(self):
        self.c.update(gasoline_positions=2)
        other=Vehicle(2,2,'lpg','cashier',10,2,5,3,4,2,1)
        rows,_,_=Station(self.c).run([v(1),other])
        self.assertEqual(rows[0]['finish_wait'],5)
    def test_cutoff_utilization(self):
        self.c['duration_seconds']=5
        rows,m,_=Station(self.c).run([v(1)])
        self.assertEqual(m['completed_in_window'],0)
        self.assertEqual(m['completed_after_drain'],1)
        self.assertEqual(m['drain_seconds'],12)
        self.assertEqual(m['gasoline_pump_utilization'],1)
        self.assertAlmostEqual(m['attendant_utilization'],.4)
    def test_pos(self):
        rows,m,_=Station(self.c).run([v(1,payment='pos')])
        self.assertEqual(rows[0]['exit'],15)
        self.assertAlmostEqual(m['attendant_utilization'],.09)
        self.assertEqual(m['cashier_utilization'],0)
    def test_crn(self):
        c=dict(self.c,gasoline_positions=3,attendants=4)
        self.assertEqual(generate_vehicles(self.c,self.p,42),generate_vehicles(c,self.p,42))
    def test_seed_jump(self):
        self.assertEqual(replication_seed(42,0),42)
        rng=LCG(42)
        for _ in range(1_000_000): rng.random()
        self.assertEqual(replication_seed(42,1),rng.state)
    def test_full_run_conservation(self):
        c,p=load_inputs(); rows,m,events=simulate(c,p)
        self.assertEqual(m['arrived'],m['completed_after_drain'])
        self.assertEqual(m['arrived'],m['completed_in_window']+m['unfinished_at_cutoff'])
        self.assertEqual(len(rows),m['arrived'])
        for r in rows:
            self.assertGreaterEqual(r['total_wait'],-1e-9)
            self.assertAlmostEqual(r['fuel_service'],r['setup']+r['flow']+r['finish'])
            self.assertAlmostEqual(r['time_in_system'],r['total_wait']+r['fuel_service']+r['payment_service']+r['walk']+r['departure'])
        for k,x in m.items():
            if k.endswith('_utilization'): self.assertTrue(0<=x<=1+1e-9)
        self.assertTrue(all(a['time_seconds']<=b['time_seconds'] for a,b in zip(events,events[1:])))
    def test_empty(self):
        rows,m,_=Station(self.c).run([])
        self.assertEqual(rows,[]); self.assertEqual(m['arrived'],0); self.assertEqual(m['cashier_utilization'],0)

if __name__=='__main__': unittest.main()
